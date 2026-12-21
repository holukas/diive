"""
GUI.APP: APPLICATION BOOTSTRAP & MAIN WINDOW
============================================

`MainWindow` is a `QTabWidget`-hosting window that is agnostic to concrete
tabs: it iterates `registry.TAB_CLASSES`, instantiates each `DiiveTab`, and
adds it. `run()` boots the `QApplication` and enters the event loop.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import copy
import threading
import time
import weakref
from datetime import datetime
from functools import partial
from importlib import import_module
from pathlib import Path

import pandas as pd

from PySide6.QtCore import QByteArray, QEvent, QEventLoop, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QTabBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import diive
from diive.core.utils.console import info, success, warn
from diive.gui import config, db, events, metadata_store, site, theme
from diive.gui.tabs.base import ADD_DECLINED_KEY
from diive.gui.registry import (
    MENU_TAB_CLASSES,
    MENU_TABS,
    SINGLE_INSTANCE_TABS,
    TAB_CLASSES,
)
from diive.core.io.files import ALLOWED_TIMESTAMP_NAMES
from diive.gui.widgets.column_picker import NONE_ITEM
from diive.gui.widgets.daterange_dialog import DateRangeDialog
from diive.gui.widgets.menu import studio_menu
from diive.gui.widgets.open_data_dialog import OpenDataDialog
from diive.gui.widgets.worker import WorkerRunner, shutdown_process_pool

#: Source name of the bundled example dataset (also its title-bar label).
_EXAMPLE_SOURCE = "example data (CH-DAV)"

#: Library modules imported on a background thread once the window is up
#: (`MainWindow.start_preimport`). Menu tabs import their modules on first open,
#: and these (the flux chain and with it scikit-learn, shap and the gap-filling
#: and outlier modules most menu tabs share) froze that first open for about
#: 1 s (P8). Library modules only: Qt objects must not be made off the GUI thread.
_PREIMPORT_MODULES = ("diive.flux.postprocessingchain", "diive.flux.partitioning")

#: Old menu labels still found in saved projects, mapped to the current label.
_RENAMED_MENU_LABELS = {"Flux processing chain": "Flux post-processing chain"}

#: Menu tabs merged into another tab: old label -> (new label, state preset,
#: renamed control keys, controls the old tab did not have). A project saved
#: with an old tab reopens as the new one, preset to the old tab's variant,
#: with its saved controls carried over.
_MERGED_MENU_TABS = {
    "Nighttime partitioning (ONEFlux)": (
        "NEE partitioning", {"method": "nighttime", "mode": "oneflux"}, {}, {}),
    "Nighttime partitioning (REddyProc)": (
        "NEE partitioning", {"method": "nighttime", "mode": "reddyproc"}, {}, {}),
    # The old daytime ONEFlux tab had no gap-filled NEE input. Without "(none)"
    # the picker would guess one, possibly from another u* scenario, and change
    # the results in windows without measured nighttime NEE (L325).
    "Daytime partitioning (ONEFlux)": (
        "NEE partitioning", {"method": "daytime", "mode": "oneflux"}, {},
        {"nee_f": NONE_ITEM}),
    # The old daytime REddyProc tab called its gap-filled drivers "ta" / "sw_in".
    "Daytime partitioning (REddyProc)": (
        "NEE partitioning", {"method": "daytime", "mode": "reddyproc"},
        {"ta": "ta_f", "sw_in": "sw_in_f"}, {}),
}


def _migrate_merged_tab(label: str, state: dict) -> tuple[str, dict]:
    """The new label and state for a tab saved under a merged label (see
    ``_MERGED_MENU_TABS``). Other labels pass through unchanged."""
    if label not in _MERGED_MENU_TABS:
        return label, state
    new_label, preset, renames, added = _MERGED_MENU_TABS[label]
    controls = {renames.get(k, k): v for k, v in (state.get("controls") or {}).items()}
    return new_label, {**state, **preset, "controls": {**added, **controls}}


def _namespace_metadata(raw: dict, key: str) -> dict:
    """Coerce a persisted ``variable_metadata`` blob to the per-dataset shape
    ``{dataset_key: {"tags": ..., "descriptions": ...}}``.

    Already-namespaced blobs pass through unchanged. Older non-namespaced ones —
    a single ``{"tags":..,"descriptions":..}`` or the legacy flat ``{name:[tags]}``
    — are migrated under ``key`` so a user's existing tags survive the upgrade
    (attached to whichever dataset loads first, since the old format didn't record
    which dataset they belonged to).
    """
    if not raw:
        return {}

    def _is_userdata(v) -> bool:
        return isinstance(v, dict) and (not v or "tags" in v or "descriptions" in v)

    if not ("tags" in raw or "descriptions" in raw) and all(
            _is_userdata(v) for v in raw.values()):
        return dict(raw)  # already namespaced by dataset
    if "tags" in raw or "descriptions" in raw:
        userdata = raw  # a single (non-namespaced) user_data dict
    else:
        userdata = {"tags": raw, "descriptions": {}}  # legacy flat name->tags
    return {key: userdata}


def ask_save_changes(parent, question: str) -> str:
    """Ask whether to save unsaved changes: ``"save"``, ``"discard"`` or
    ``"cancel"``.

    Module level so tests can answer it without showing the box: a modal dialog
    nobody clicks blocks a test run for good. Test files that close a
    ``MainWindow`` patch it, e.g. ``monkeypatch.setattr("diive.gui.app.
    ask_save_changes", lambda *a: "discard")``.
    """
    btn = QMessageBox.StandardButton
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Unsaved changes")
    box.setText(question)
    box.setInformativeText("Changes you don't save are lost.")
    box.setStandardButtons(btn.Save | btn.Discard | btn.Cancel)
    box.button(btn.Discard).setText("Don't save")
    box.setDefaultButton(btn.Save)
    box.setEscapeButton(btn.Cancel)
    box.exec()
    clicked = box.standardButton(box.clickedButton())
    return {btn.Save: "save", btn.Discard: "discard"}.get(clicked, "cancel")


def _read_startup_data(last_project):
    """Read the last project, or the bundled example if that fails (worker side).

    Returns ``("project", DiiveProject)`` or ``("example", DataFrame)``. File
    reading only, so it runs off the GUI thread while the splash spins.
    """
    # The Overview's first render needs scipy.stats (for the stats band), and
    # `import diive` no longer loads it. Importing it here, while the splash
    # spins, takes it out of the render that freezes the window (P6, P7).
    import scipy.stats  # noqa: F401
    if last_project:
        from diive.core.io.project import load_project
        try:
            return "project", load_project(last_project)
        except Exception:
            pass  # an unreadable last project falls back to the example
    return "example", diive.load_exampledata_parquet()


def _preimport(modules) -> None:
    """Import `modules` (worker thread side, see `_PREIMPORT_MODULES`)."""
    for name in modules:
        try:
            import_module(name)
        except Exception:  # noqa: BLE001
            pass  # the tab that needs it imports it again and reports the error


def _export_data(data, path: Path, ts_name: str, is_csv: bool) -> None:
    """Write `data` as CSV or diive-format parquet (worker side)."""
    if is_csv:
        data.to_csv(path, index_label=ts_name)
    else:
        diive.save_parquet(
            filename=path.stem, data=data, outpath=str(path.parent),
            enforce_diive_format=True, timestamp_name=ts_name)


class _StudioTabBar(QTabBar):
    """Studio pill tab bar that tints the always-on (system) tabs.

    Per-tab colours can't be expressed in the pill QSS (a stylesheet can't
    target an individual `::tab`), so the always-on Overview/Log tabs are
    distinguished by painting a faint slate wash over their pill after the base
    style has drawn it. `system_widgets` (the always-on tabs' page widgets) is
    assigned by `MainWindow`; identity-based so it survives tab reordering.
    """

    _WASH = QColor(58, 77, 92, 30)  # ACCENT (#3A4D5C) at low alpha

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.system_widgets: set = set()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self.system_widgets:
            return
        tw = self.parentWidget()  # the hosting QTabWidget
        radius = float(theme.manager.tokens.get("RADIUS", "12"))
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._WASH)
        for i in range(self.count()):
            page = tw.widget(i) if tw is not None else None
            if page is None or page not in self.system_widgets:
                continue
            # Inset to the visible pill (QSS margin: 6px vertical, 4px horizontal).
            pill = QRectF(self.tabRect(i)).adjusted(4, 6, -4, -6)
            p.drawRoundedRect(pill, radius, radius)
        p.end()


class _StudioRoot(QWidget):
    """Root container for the frameless Studio chrome.

    Paints a soft-gradient backdrop filling the opaque frameless window. Square
    corners (the window is not translucent — see MainWindow._build_studio_chrome
    for why) so it fills its whole rect with no unpainted corners.
    """

    _RADIUS = 0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("studioroot")

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, self._RADIUS, self._RADIUS)
        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor("#FCFBFA"))
        grad.setColorAt(0.55, QColor("#F6F2F4"))
        grad.setColorAt(1.0, QColor("#EFE8EF"))
        p.fillPath(path, grad)
        p.setPen(QPen(QColor(0, 0, 0, 22), 1))
        p.drawPath(path)
        p.end()


class MainWindow(QMainWindow):
    """Top-level window holding one tab per registered `DiiveTab`."""

    def __init__(self, config: dict | None = None, autoload: bool = True) -> None:
        super().__init__()
        self._config = config or {}
        self._base_title = f"diive {diive.__version__}"
        self.setWindowTitle(self._base_title)
        from diive.gui.splash import app_icon
        self.setWindowIcon(app_icon())
        # Restore saved window geometry if available, else size to screen.
        geo = self._config.get("geometry")
        if geo:
            self.restoreGeometry(QByteArray.fromBase64(geo.encode("ascii")))
            self._clamp_to_screen()
        else:
            self._size_to_screen()
        # The stylesheet is applied app-wide by theme.manager (see run()), so
        # live edits propagate everywhere; no per-window stylesheet here.

        # Retain the DiiveTab instances for the window's lifetime. Qt owns the
        # QWidgets, but the Python tab objects (which hold the signal slots,
        # e.g. PlottingTab._render) would otherwise be garbage-collected after
        # this loop, leaving their signal connections inert.
        # `_full_data` holds the complete loaded record (plus any engineered
        # features); `_data` is `_full_data` optionally narrowed to `_range`
        # (a (start, end) tuple) for a non-destructive date-range subselection.
        # Tabs always see `_data`. Reset restores the full range.
        self._full_data = None
        self._data = None
        self._range: tuple | None = None
        # Active app-wide variable subset (from the Select-variables tab), or None
        # for the full variable list. Like `_range`, it narrows `_data` (via
        # `dv.keep_vars`) non-destructively — the full record stays in `_full_data`
        # and the subset is resettable. Pinned tabs are skipped by `_push_data`,
        # so a frozen tab keeps its own (unsubset) dataset.
        self._var_subset: list | None = None
        self._source = ""
        self._created: set = set()  # user-engineered feature column names
        # EVENT_* columns this session created from the event list, so reconciling
        # never drops an EVENT_-named column that arrived as plain data.
        self._event_columns: set = set()
        # What `_sync_event_columns` last matched: the events' (name, start,
        # end) and a weak reference to the full frame it checked.
        self._events_synced: tuple | None = None
        # Per-variable user metadata (tags/notes) is persisted namespaced by
        # dataset, so the same column name in two datasets keeps separate tags.
        self._dataset_key: str | None = None
        self._saved_metadata: dict = dict(self._config.get("variable_metadata") or {})
        # Open diive project (folder), if any — set by Open/Save-as project.
        self._project_dir: Path | None = None
        self._project_name: str | None = None
        self._last_project_dir: str = self._config.get("last_project_dir") or ""
        self._run_viewer = None  # RunViewer of File > Open run result, made on first use
        self._last_project: str = self._config.get("last_project") or ""
        self._menu_tab_list: list = []  # open menu-activated tabs (multi-instance)
        # File reads/writes (project open/save, export, startup load) run on this
        # worker; the GUI-thread follow-up for the job in flight sits in
        # `_io_then`. `_io_actions` (the menu entries that start or replace a
        # load/save) are disabled while a job runs.
        self._io = WorkerRunner(self)
        self._io.done.connect(self._on_io_done)
        self._io.failed.connect(self._on_io_failed)
        self._io_then: tuple | None = None
        self._io_actions: list = []
        self._startup_done = None  # `run()`'s callback for the deferred first load
        self._preimport_thread: threading.Thread | None = None
        # Unsaved changes since the last open/load or project save (L324). Set by
        # `_mark_modified`, cleared by `_mark_clean`. Notes saved in the Metadata
        # explorer emit no signal, so the user tags/notes are also compared with
        # their state at the last open/save (`_has_unsaved_changes`).
        self._modified = False
        self._edit_count = 0  # bumped on every change; a save checks it is unchanged
        self._clean_user_data: dict = {}
        self._last_save_ok = False  # outcome of the last project save
        self._title = self._base_title  # window title without the '*' marker

        self._tabs = []
        self._header = None  # the Studio header, set by _build_studio_chrome
        self._studio_tabs = False  # Studio pill tabs carry favicon-style glyphs
        self._tabwidget = QTabWidget()
        # Custom tab bar so the always-on Overview/Log tabs read slightly
        # differently (a faint slate wash); set before adding tabs.
        self._tabwidget.setTabBar(_StudioTabBar())
        for tab_cls in TAB_CLASSES:
            tab = tab_cls()
            self._tabs.append(tab)
            self._tabwidget.addTab(tab.widget(), tab.title)
        # The always-on tabs' page widgets — tinted by the tab bar and protected
        # from rename. Identity-based, so it survives reordering.
        self._system_widgets = {t.widget() for t in self._tabs}
        self._tabwidget.tabBar().system_widgets = self._system_widgets
        # Tabs can be dragged to reorder and renamed by double-clicking. Menu
        # tabs get a (custom, clearly visible) close button on open; the
        # always-on Overview/Log are removed here so they stay open.
        self._tabwidget.setTabsClosable(True)
        self._tabwidget.setMovable(True)
        bar = self._tabwidget.tabBar()
        for i in range(self._tabwidget.count()):
            bar.setTabButton(i, QTabBar.ButtonPosition.RightSide, None)
        self._tabwidget.tabCloseRequested.connect(self._on_tab_close)
        self._tabwidget.currentChanged.connect(self._on_current_tab_changed)
        # Rename only on a *left* double-click. tabBarDoubleClicked fires for any
        # button, so an event filter records the last double-click button and the
        # rename slot ignores middle/right ones.
        self._last_tab_dblclick_left = True
        self._tabwidget.tabBar().installEventFilter(self)
        self._tabwidget.tabBarDoubleClicked.connect(self._rename_tab)
        # Per-tab "pin" (freeze data): pinned tabs keep their current dataset and
        # are skipped by data pushes. Toggle via the tab's right-click menu.
        self._pinned: set = set()
        bar = self._tabwidget.tabBar()
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        bar.customContextMenuRequested.connect(self._tab_context_menu)
        # A project saves the tab order, the variable metadata and the site.
        bar.tabMoved.connect(self._mark_modified)
        metadata_store.manager.changed.connect(self._mark_modified)
        site.manager.changed.connect(self._mark_modified)

        # Variable-list "Edit metadata…" (any tab) opens the Metadata explorer.
        metadata_store.manager.editRequested.connect(self._edit_metadata)
        # Variable-list "Rename…" (any tab) prompts for a new name and applies it.
        metadata_store.manager.renameRequested.connect(self._rename_one_variable)
        # Variable-list "Delete…" (any tab) confirms and drops the column.
        metadata_store.manager.deleteRequested.connect(self._delete_variable)
        # "Send to Meteo screening" (Database explorer) opens the screening tab.
        db.manager.screeningRequested.connect(self._send_to_meteo_screening)

        # Keep each event's 0/1 flag column in sync with the event list, and the
        # menu toggle in sync with the visibility flag (which the Events tab also
        # edits). The Overview reacts to the same signal to redraw its overlays.
        events.manager.changed.connect(self._on_events_changed)
        # A category-palette recolour is presentation-only: just redraw the
        # Overview overlays (no flag-column rebuild).
        events.manager.categories_changed.connect(self._on_event_categories_changed)
        # A card's "show on Overview" jumps to the Overview and zooms to the event.
        events.manager.focus_requested.connect(self._focus_event_on_overview)

        # The GUI has a single look: the frameless Studio shell (custom header +
        # pill tabs).
        self._build_studio_chrome()

        # Auto-load on startup (the last project, else the example). The real
        # launch passes autoload=False and defers this onto the event loop so the
        # splash spinner animates (see `run`); tests build with the default.
        if autoload:
            self._initial_load()

    def _build_studio_chrome(self) -> None:
        """Frameless rounded shell: custom header + tabs."""
        from diive.gui.icons import menu_icon
        from diive.gui.widgets.frameless import FramelessResizeHelper
        from diive.gui.widgets.header_bar import StudioHeaderBar

        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        # NOTE: deliberately NOT WA_TranslucentBackground. A translucent top-level
        # is a Windows *layered* window, and an embedded VTK/OpenGL render window
        # (the 3-D surface tab's canvas) cannot composite into a layered window —
        # it paints nothing and the tab behind it shows through. The window is a
        # plain opaque frameless rectangle (square corners).
        self._tabwidget.setObjectName("studiotabs")  # scopes the pill-tab QSS
        # Studio pills carry a small favicon-style glyph; give the always-on
        # tabs theirs now and flag later menu tabs to get one on open.
        self._studio_tabs = True
        # Favicon-style glyph on each pill, kept at its native 16px so it stays
        # crisp (the row height is grown via the tab font-size in the QSS, which
        # QTabWidget honours without top-aligning the inactive tabs).
        self._tabwidget.setIconSize(QSize(16, 16))
        for i in range(self._tabwidget.count()):
            self._tabwidget.setTabIcon(i, menu_icon(self._tabwidget.tabText(i)))

        root = _StudioRoot()
        rlay = QVBoxLayout(root)
        rlay.setContentsMargins(8, 8, 8, 8)
        rlay.setSpacing(6)

        self._header = StudioHeaderBar()
        # Each top-level menu (File, Data, Plot, …) becomes an inline dropdown
        # button in the header instead of a native menu bar. Studio menus are
        # translucent so the QSS rounds their corners into a white card (no
        # square popup-shadow artefact).
        def _add_menu(name):
            # Frameless + translucent (via studio_menu) so the QSS-rounded white
            # card has no opaque (black) corners and no native popup shadow.
            m = studio_menu(self)
            self._header.add_menu(name, m)
            return m
        self._build_menus(_add_menu)

        # Reflect the database-connection state as a header pill.
        db.manager.changed.connect(self._refresh_db_pill)
        self._refresh_db_pill()

        rlay.addWidget(self._header)
        rlay.addWidget(self._tabwidget, 1)
        self.setCentralWidget(root)

        # No status bar: the frameless Studio shell has no use for the
        # QMainWindow status bar's empty grey strip below the rounded card.
        # Transient feedback goes to the Log tab instead (see _notify).
        self.setStatusBar(None)

        # Native edge/corner resize (frameless windows lose the OS grips).
        self._resize_helper = FramelessResizeHelper(self, root)

    def _size_to_screen(self) -> None:
        """Size the window relative to the available screen and center it."""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1100, 720)
            return
        avail = screen.availableGeometry()
        self.resize(int(avail.width() * 0.88), int(avail.height() * 0.88))
        frame = self.frameGeometry()
        frame.moveCenter(avail.center())
        self.move(frame.topLeft())

    def show_filling_workarea(self) -> None:
        """Show the window filling the screen's available work area.

        Used instead of ``showMaximized()`` for the frameless/translucent Studio
        shell: a frameless maximize on Windows covers the *full* screen including
        the taskbar, which hides the bottom of the active tab (a plot's x-axis
        label and the canvas toolbar) behind it. ``availableGeometry()`` excludes
        the taskbar, so the whole window stays on the visible work area.

        Also lowers the window's minimum size: the Overview's height-for-width
        stats band reports a very tall *minimum* (its single-column height at the
        minimum width), which otherwise forces the window taller than the work
        area -- the layout-enforced floor cannot be met, so the bottom of every
        tab is clipped off-screen. At real (wide) sizes the band is only a row or
        two tall, so a modest floor is safe.
        """
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.setMinimumSize(min(1000, avail.width()), min(640, avail.height()))
            self.setGeometry(avail)
        self.show()

    def _clamp_to_screen(self) -> None:
        """Keep a restored window within the current screen's available area.

        A geometry saved on a larger or secondary monitor (or before a resolution
        change) can place the window's bottom/right off-screen. On the frameless
        Studio shell that silently hides whatever sits at the bottom of the active
        tab — most visibly the newest Log output, with the scrollbar's lower end
        unreachable. Shrink to fit and nudge fully back on-screen.
        """
        if self.isMaximized() or self.isFullScreen():
            return  # Qt already fits these to the screen
        frame = self.frameGeometry()
        screen = QApplication.screenAt(frame.center()) or QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        w = min(frame.width(), avail.width())
        h = min(frame.height(), avail.height())
        if w != frame.width() or h != frame.height():
            self.resize(w, h)
            frame = self.frameGeometry()
        x = min(max(frame.x(), avail.x()), avail.right() - frame.width() + 1)
        y = min(max(frame.y(), avail.y()), avail.bottom() - frame.height() + 1)
        if x != frame.x() or y != frame.y():
            self.move(x, y)

    def _refresh_db_pill(self) -> None:
        """Sync the header's database-connection pill with ``db.manager``."""
        if self._header is not None:
            self._header.set_db_status(db.manager.connected, db.manager.status_text())

    def _build_menus(self, add_menu) -> None:
        """Populate the menu tree, creating each top-level menu via `add_menu`.

        `add_menu(name) -> QMenu` decouples the menu contents from the shell:
        the Studio chrome passes a callback that adds each menu as an inline
        dropdown button in the header bar.
        """
        from diive.gui.icons import menu_icon

        def _act(text, slot, shortcut=None):
            """A QAction with a keyword-matched menu icon."""
            action = QAction(menu_icon(text), text, self)
            if shortcut:
                action.setShortcut(shortcut)
            action.triggered.connect(slot)
            return action

        def _io_act(text, slot, shortcut=None):
            """An action that loads or saves data: disabled while a file job runs."""
            action = _act(text, slot, shortcut)
            self._io_actions.append(action)
            return action

        _menu_tab_act = self._menu_tab_action  # shorthand, used throughout below

        file_menu = add_menu("&File")
        file_menu.addAction(_io_act("&Open data file...", self._open_file, "Ctrl+O"))
        file_menu.addAction(_io_act("Open &project...", self._open_project, "Ctrl+Shift+O"))
        file_menu.addAction(_act("Open &run result...", self._open_run_result))
        file_menu.addSeparator()
        file_menu.addAction(_io_act("&Save project", self._save_project, "Ctrl+S"))
        file_menu.addAction(_io_act("Save project &as...", self._save_project_as, "Ctrl+Shift+S"))
        file_menu.addSeparator()
        file_menu.addAction(_io_act("&Export data as...", self._save_file))
        file_menu.addSeparator()
        # Database I/O (InfluxDB) folded in from its own former top-level menu as
        # a "Database ▸" submenu — it's just another data source/sink. Internal
        # for now: shown only with the optional 'db' extra (the public exe leaves
        # it out), so other users never see a feature they cannot use.
        if db.influxdb_available():
            db_submenu = studio_menu(self)
            for label in MENU_TABS.get("Database", {}):
                db_submenu.addAction(_menu_tab_act(label))
            db_action = file_menu.addMenu(db_submenu)
            db_action.setText("&Database")
            db_action.setIcon(menu_icon("Database"))
            file_menu.addSeparator()
        file_menu.addAction(_act("E&xit", self.close, "Ctrl+Q"))

        data_menu = add_menu("&Data")
        # Date-range subselection paired with its reset.
        data_menu.addAction(_act("Select date &range...", self._select_daterange, "Ctrl+R"))
        self._reset_range_act = _act("Reset to &full range", self._reset_range)
        self._reset_range_act.setEnabled(False)
        data_menu.addAction(self._reset_range_act)
        data_menu.addSeparator()
        # Variable subselection paired with its reset.
        data_menu.addAction(_menu_tab_act("Select variables"))
        self._reset_subset_act = _act("Reset to all &variables", self._reset_var_subset)
        self._reset_subset_act.setEnabled(False)
        data_menu.addAction(self._reset_subset_act)
        data_menu.addSeparator()
        # Record subselection (rows kept on a condition variable) -- a sibling of
        # the date-range and variable subsets above.
        data_menu.addAction(_menu_tab_act("Select records by condition"))
        # Events (time-stamped annotations over the data) folded in from their
        # own former top-level menu: the Events tab, then a quick "add one" and a
        # master toggle for showing them on plots.
        data_menu.addSection("Events")
        for label in MENU_TABS.get("Events", {}):
            data_menu.addAction(_menu_tab_act(label))
        data_menu.addAction(_act("Add e&vent...", self._add_event))
        self._show_events_act = QAction(
            menu_icon("Show events"), "Show e&vents on plots", self)
        self._show_events_act.setCheckable(True)
        self._show_events_act.setChecked(events.manager.visible)
        self._show_events_act.toggled.connect(events.manager.set_visible)
        data_menu.addAction(self._show_events_act)

        # Variables: create new columns (feature engineer, timestamp), a
        # separator, then manage existing ones (rename, metadata), then a
        # "Calculate" section with the derived-variable calculators. Built
        # manually so the "Add timestamp column..." action interleaves with the
        # create tabs and the Calculate section sits at the end.
        variables_menu = add_menu("&Variables")
        variables_menu.addAction(_menu_tab_act("Feature engineering"))
        variables_menu.addAction(_menu_tab_act("Combine variables"))
        variables_menu.addAction(_act("Add timestamp co&lumn...", self._add_timestamp_column))
        variables_menu.addSeparator()
        variables_menu.addAction(_menu_tab_act("Rename variables"))
        variables_menu.addAction(_menu_tab_act("Metadata explorer"))
        variables_menu.addSection("Calculate")
        variables_menu.addAction(_menu_tab_act("VPD (TA + RH)"))
        variables_menu.addAction(_menu_tab_act("Potential radiation"))

        for menu_name, group in MENU_TABS.items():
            if menu_name in ("Data", "Variables", "Events", "Database", "Corrections"):
                # Built manually / folded elsewhere: Data & Variables have
                # interleaved actions; Events folds into Data; Database folds into
                # File; Corrections joins Outliers in the combined Cleaning menu.
                continue
            if menu_name == "Outliers":
                # Combined "Cleaning" menu: the two per-variable data-cleaning
                # families (outlier detection + corrections) under one top-level
                # menu, split by section.
                menu = add_menu("&Cleaning")
                menu.addSection("Outliers")
                for label in group:
                    menu.addAction(_menu_tab_act(label))
                    # Set the stepwise screening (multi-method) apart from the
                    # single-method outlier filters below it.
                    if label == "Stepwise screening":
                        menu.addSeparator()
                menu.addSection("Corrections")
                for label in MENU_TABS.get("Corrections", {}):
                    menu.addAction(_menu_tab_act(label))
                continue
            menu = add_menu(f"&{menu_name}")
            for label in group:
                # Set the 3-D surface (GPU/VTK) apart from the 2-D plot methods.
                if menu_name == "Plot" and label == "3D surface":
                    menu.addSeparator()
                # Set the random-uncertainty tool apart from the partitioning tab.
                if menu_name == "Flux" and label == "Random uncertainty (PAS20)":
                    menu.addSeparator()
                menu.addAction(_menu_tab_act(label))
                # Set the full post-processing chain apart from the standalone tools.
                if menu_name == "Flux" and label == "Flux post-processing chain":
                    menu.addSeparator()

        help_menu = add_menu("&Help")
        help_menu.addAction(_io_act("Load &example data", self._load_example))
        help_menu.addSeparator()
        help_menu.addAction(_act("&User manual", self._user_manual))
        help_menu.addAction(_act("&Changelog", self._changelog))
        help_menu.addSeparator()
        help_menu.addAction(_act("View on &GitHub", self._view_on_github))
        help_menu.addAction(_act("&Report an issue", self._report_issue))
        help_menu.addAction(_act("diive on &PyPI", self._view_on_pypi))
        help_menu.addSeparator()
        help_menu.addAction(_act("&About", self._about))

    def _menu_tab_action(self, label: str) -> QAction:
        """A QAction that opens the menu tab with the given label.

        The label rides on the action's `data()` and the slot is a *bound
        method*, deliberately: PySide6 keeps only a weak reference to a bound
        method's receiver, while a `lambda` is held inside the connection on
        Qt's C++ side, where Python's collector cannot follow it. Since these
        actions are parented to the window, a `self`-capturing lambda closed the
        loop window -> QAction -> connection -> lambda -> window with no link
        Python can see, and no `MainWindow` was ever collected (measured: 4
        built, dropped, `gc.collect()` -> 4 still live).
        """
        from diive.gui.icons import menu_icon
        # Escape '&' so Qt doesn't read it as a mnemonic marker (would render
        # "Gaps & coverage" as an underlined "Gaps _coverage").
        act = QAction(menu_icon(label), label.replace("&", "&&"), self)
        act.setData(label)
        act.triggered.connect(self._on_menu_tab_action)
        return act

    def _on_menu_tab_action(self, _checked: bool = False) -> None:
        """Open the menu tab named by the sending action's `data()`."""
        act = self.sender()
        if act is not None:
            self._open_menu_tab(act.data())

    def _data_for(self, tab):
        """Dataset a tab should receive: the active (range/subset-narrowed)
        `_data`, except for tabs that opt into the full record via
        `wants_full_data` (the Select-variables tab, which must see every column
        to let the user pick a subset)."""
        if getattr(tab, "wants_full_data", False) and self._full_data is not None:
            return self._full_data
        return self._data

    def _push_data(self) -> None:
        for tab in self._tabs:
            if tab in self._pinned:
                continue  # frozen: keep its own dataset
            self._deliver(tab)

    def _deliver(self, tab) -> None:
        """Push the current dataset to `tab` if it is the visible tab; otherwise
        mark it stale so it catches up when shown (`_on_current_tab_changed`).

        Most tabs re-render or recompute on a push, so pushing to hidden ones made
        every data change cost one render per open tab (39 s with 62 tabs open).
        """
        if tab.widget() is self._tabwidget.currentWidget():
            tab._data_stale = False
            tab.on_data_loaded(self._data_for(tab), self._created)
        else:
            tab._data_stale = True

    def _on_current_tab_changed(self, index: int) -> None:
        """Bring a stale tab up to date as it is shown."""
        widget = self._tabwidget.widget(index)
        tab = next((t for t in self._tabs if t.widget() is widget), None)
        if tab is not None and getattr(tab, "_data_stale", False) \
                and tab not in self._pinned and self._data is not None:
            self._deliver(tab)

    def _set_data(self, df, source: str, persist_metadata: bool = True) -> None:
        """Set a freshly loaded dataset, reset created features + range, push.

        `persist_metadata=False` loads a *clean* dataset: no saved tags/notes are
        applied and none are kept for it (used for the bundled example data, which
        should always open pristine).
        """
        self._full_data = df
        self._source = source
        self._range = None  # a new dataset starts at its full range
        self._var_subset = None  # and on its full variable list
        self._created = set()  # fresh dataset has no user-created features
        self._event_columns = set()  # rebuilt below from the live event list
        # A plain load leaves any open project; `_open_project` re-sets these
        # after calling here, so Ctrl+S can't overwrite a project with other data.
        self._project_dir = None
        self._project_name = None
        store = metadata_store.manager.store
        # Stash the outgoing dataset's user edits (tags/notes) before the store
        # is reset, so switching datasets — or reloading this one — keeps them.
        if self._dataset_key is not None:
            self._saved_metadata[self._dataset_key] = store.user_data()
        elif persist_metadata:  # first persisted load: migrate any old global config
            self._saved_metadata = _namespace_metadata(self._saved_metadata, source)
        # Reset per-variable metadata to an "original" baseline for the new columns.
        store.record_original(
            df.columns, operation=f"Imported from {source}",
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"))
        if persist_metadata:
            store.load_user_data(self._saved_metadata.get(source) or {})
            self._dataset_key = source
        else:  # clean dataset: don't apply or keep any tags, and purge stale ones
            self._saved_metadata.pop(source, None)
            self._dataset_key = None
        metadata_store.manager.notify()
        # Recreate each event's 0/1 column on the new index (events persist across
        # loads; this also matches the EVENT_ columns a project's parquet carries).
        self._sync_event_columns()
        self._apply_range()
        self._tabwidget.setCurrentIndex(0)  # show the Overview tab on load
        self._mark_clean()  # a freshly loaded dataset has nothing to save yet

    # --- unsaved changes (L324) ------------------------------------------
    def _mark_modified(self, *_args) -> None:
        """Note a change a project save would keep (data, range, variable
        subset, metadata, events, site, open tabs). Takes and ignores signal
        arguments, so it connects to any signal directly."""
        self._edit_count += 1
        if not self._modified:
            self._modified = True
            self._show_title()

    def _mark_clean(self, user_data: dict | None = None) -> None:
        """Nothing left to save: after an open/load or a successful save.
        `user_data` is the saved tags/notes (default: the current ones)."""
        self._modified = False
        self._clean_user_data = (user_data if user_data is not None
                                 else metadata_store.manager.store.user_data())
        self._show_title()

    def _has_unsaved_changes(self) -> bool:
        if self._full_data is None:
            return False
        return (self._modified or metadata_store.manager.store.user_data()
                != self._clean_user_data)

    def _show_title(self) -> None:
        """Window and header title, with a leading '*' while there are unsaved
        changes."""
        title = f"*{self._title}" if self._modified else self._title
        self.setWindowTitle(title)
        if self._header is not None:
            self._header.set_title(title)

    def _confirm_discard(self, action: str) -> bool:
        """Before `action` replaces the current work: if it has unsaved changes,
        ask Save / Don't save / Cancel. True means go on.

        Save writes the project (Save as when no project is open yet) and goes
        on only once that write has succeeded.
        """
        if not self._has_unsaved_changes():
            return True
        answer = ask_save_changes(self, f"Save changes before {action}?")
        if answer == "discard":
            return True
        if answer != "save":
            return False
        return self._save_and_wait()

    def _save_and_wait(self) -> bool:
        """Save the project and block until the write is done. True on success,
        False if it failed or the user cancelled the Save as dialog."""
        self._wait_for_io()  # a job in flight would refuse the save
        self._last_save_ok = False
        if self._project_dir is not None:
            started = self._write_project_async(self._project_dir, self._project_name)
        else:
            started = self._save_project_as()
        if not started:
            return False
        self._wait_for_io()
        return self._last_save_ok

    def _apply_range(self) -> None:
        """Derive `_data` from `_full_data` (+ active `_range`) and push to tabs.

        The full record is kept in `_full_data`, so narrowing or resetting the
        range is non-destructive. The window title reflects the active window.
        """
        if self._full_data is None:
            return
        if self._range is None:
            self._data = self._full_data
            title = f"{self._base_title} — {self._source}"
        else:
            start, end = self._range
            self._data = diive.times.keep_daterange(self._full_data, start, end)
            title = (f"{self._base_title} — {self._source} "
                     f"[{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}]")
        # Then narrow to the active variable subset. Names that no longer exist
        # (deleted/renamed away) are dropped here, so a stale subset can't raise.
        total = len(self._full_data.columns)
        if self._var_subset:
            keep = [v for v in self._var_subset if v in self._data.columns]
            if keep:
                self._data = diive.keep_vars(self._data, keep)
                title += f" [{len(keep)} of {total} variables]"
        self._title = title
        # Every change to the data, the date range or the variable subset ends
        # here. A load or a save clears the mark again right after.
        self._mark_modified()
        self._show_title()
        self._reset_range_act.setEnabled(self._range is not None)
        self._reset_subset_act.setEnabled(bool(self._var_subset))
        self._push_data()

    def _select_daterange(self) -> None:
        """Pick a from/to window and narrow the dataset to it (non-destructive)."""
        if self._full_data is None or self._full_data.empty:
            QMessageBox.information(self, "Select date range", "No data loaded yet.")
            return
        full_start = self._full_data.index.min()
        full_end = self._full_data.index.max()
        cur_start, cur_end = self._range if self._range else (full_start, full_end)
        dlg = DateRangeDialog(full_start, full_end, cur_start, cur_end, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        start, end = dlg.selected_range()
        self._range = None if (start <= full_start and end >= full_end) else (start, end)
        self._apply_range()
        if self._data is not None:
            info(f"Date range: {len(self._data)} records selected")

    def _reset_range(self) -> None:
        """Revert to the full loaded date range (discard the subselection)."""
        if self._range is None:
            return
        self._range = None
        self._apply_range()
        success("Reverted to full date range")

    def _edit_metadata(self, name: str) -> None:
        """Open (or focus) the Metadata explorer and select `name` there."""
        self._open_menu_tab("Metadata explorer")  # single-instance: focuses/opens
        for tab in self._menu_tab_list:
            if getattr(tab, "_menu_label", None) == "Metadata explorer":
                tab.select_variable(name)
                break

    def _send_to_meteo_screening(self, payload) -> None:
        """Open (or focus) the Meteo screening tab and hand it the staged field."""
        label = "Meteo screening (database)"
        self._open_menu_tab(label)  # single-instance: focuses/opens
        for tab in self._menu_tab_list:
            if getattr(tab, "_menu_label", None) == label:
                tab.load_staged(payload)
                break

    def _open_menu_tab(self, label: str) -> None:
        """Open a menu-activated tab.

        Most tabs open a new, numbered instance each time (Heatmap 1, 2, ...);
        singletons (see registry.SINGLE_INSTANCE_TABS) focus the existing one.
        """
        index = 0
        if label in SINGLE_INSTANCE_TABS:
            for tab in self._menu_tab_list:
                if tab._menu_label == label:
                    self._tabwidget.setCurrentWidget(tab.widget())
                    return
            title = label
        else:
            index = self._next_menu_index(label)
            title = f"{label} {index}"

        self._wait_for_preimport()
        tab = MENU_TAB_CLASSES[label]()
        tab._menu_label = label
        tab._menu_index = index
        self._menu_tab_list.append(tab)
        self._tabs.append(tab)  # now receives data pushes
        # Build first (widget()/build sets featuresCreated) before connecting.
        idx = self._tabwidget.addTab(tab.widget(), title)
        self._tabwidget.tabBar().setTabButton(
            idx, QTabBar.ButtonPosition.RightSide,
            self._make_close_button())
        if self._studio_tabs:  # favicon-style glyph on the pill (match the label)
            from diive.gui.icons import menu_icon
            self._tabwidget.setTabIcon(idx, menu_icon(label))
        if hasattr(tab, "featuresCreated"):
            tab.featuresCreated.connect(self._add_features)
        if hasattr(tab, "subsetSelected"):
            tab.subsetSelected.connect(self._apply_var_subset)
        if hasattr(tab, "variablesRenamed"):
            tab.variablesRenamed.connect(self._rename_variables)
        # Show the tab before it gets the data: a hidden page has no real size
        # yet, so a render on the push ran at a default size and the resize at
        # show solved the layout and rendered the figure again (P16).
        self._tabwidget.setCurrentWidget(tab.widget())
        if self._data is not None:
            tab.on_data_loaded(self._data_for(tab), self._created)  # up to date on open
        # Seed the variable picker with the subset currently in effect, so a
        # freshly opened picker reflects what's actually shown.
        if hasattr(tab, "set_active_subset") and self._var_subset:
            tab.set_active_subset(self._var_subset)
        self._mark_modified()  # a project reopens the same tabs

    def start_preimport(self) -> None:
        """Import the heavy library modules of the menu tabs in the background.

        Called by `run()` once the window shows its data, so neither startup
        nor `import diive` pays for them. While it runs, the GUI thread still
        gets the GIL every few ms (longest stall measured: about 0.1 s)."""
        if self._preimport_thread is None:
            self._preimport_thread = threading.Thread(
                target=_preimport, args=(_PREIMPORT_MODULES,),
                name="diive-preimport", daemon=True)
            self._preimport_thread.start()

    def _wait_for_preimport(self) -> None:
        """Block until the background import is done.

        A menu tab imports its module on the GUI thread. Doing that while the
        background thread imports the same modules would wait on their import
        locks anyway, and two threads importing modules that import each other
        can fail with a deadlock error. So a tab opened early waits for the
        rest of the background import, which it would otherwise do itself."""
        thread = self._preimport_thread
        if thread is not None and thread.is_alive():
            thread.join()

    def _next_menu_index(self, label: str) -> int:
        """Smallest unused 1-based index among open tabs of this menu label."""
        used = {getattr(t, "_menu_index", 0)
                for t in self._menu_tab_list if t._menu_label == label}
        i = 1
        while i in used:
            i += 1
        return i

    # --- open-tab state (saved with a project) -------------------------
    def _open_tabs_state(self) -> list:
        """The open menu tabs (label/title/pinned) in tab-bar order, so a project
        can reopen the same workspace. Always-on Overview/Log are not recorded."""
        state = []
        for i in range(self._tabwidget.count()):
            widget = self._tabwidget.widget(i)
            tab = next((t for t in self._menu_tab_list if t.widget() is widget), None)
            if tab is None or getattr(tab, "_menu_label", None) not in MENU_TAB_CLASSES:
                continue
            entry = {
                "label": tab._menu_label,
                "title": self._tabwidget.tabText(i),
                "pinned": tab in self._pinned,
            }
            try:
                entry["state"] = tab.save_state()  # tab-specific inputs
            except Exception:
                entry["state"] = {}  # never let one tab's quirk break the save
            state.append(entry)
        return state

    def _close_all_menu_tabs(self) -> None:
        """Close every menu tab (e.g. before restoring a project's workspace)."""
        for tab in list(self._menu_tab_list):
            self._close_widget(tab.widget())

    def _restore_tabs(self, state) -> None:
        """Reopen the menu tabs recorded by `_open_tabs_state` (label/title/pin)."""
        for entry in state or []:
            label = entry.get("label")
            label = _RENAMED_MENU_LABELS.get(label, label)  # projects saved before a rename
            title = entry.get("title")
            tab_state = entry.get("state") or {}
            if label in _MERGED_MENU_TABS:
                # The old title names the old tab: keep the new tab's own title.
                label, tab_state = _migrate_merged_tab(label, tab_state)
                title = None
            if label not in MENU_TAB_CLASSES:
                continue  # unknown/renamed feature — skip rather than crash
            if label in MENU_TABS["Database"] and not db.influxdb_available():
                continue  # a project from an internal build; the menu is hidden here
            self._open_menu_tab(label)
            tab = self._menu_tab_list[-1] if self._menu_tab_list else None
            if tab is None:
                continue
            idx = self._tabwidget.indexOf(tab.widget())
            if idx >= 0 and title:
                self._tabwidget.setTabText(idx, title)
            # Re-apply the tab's own inputs (the list is already populated, since
            # _open_menu_tab pushed the current data). Tolerant of stale state.
            try:
                tab.restore_state(tab_state)
            except Exception:
                pass
            if entry.get("pinned"):
                self._toggle_pin(tab)
        self._tabwidget.setCurrentIndex(0)  # land on the Overview after restore

    def _on_tab_close(self, index: int) -> None:
        """Close a menu-opened tab and de-register it from data pushes.

        Only menu tabs are closable — the always-on Overview/Log have no close
        button and must also resist middle-click closing (QTabBar emits
        `tabCloseRequested` on middle-click regardless), so requests for them are
        ignored. After closing, focus falls back to the tab to the left, except
        never the Log tab (jump to Overview instead).
        """
        widget = self._tabwidget.widget(index)
        tab = next((t for t in self._menu_tab_list if t.widget() is widget), None)
        if tab is None:
            return  # always-on tab (Overview/Log): not closable
        self._menu_tab_list.remove(tab)
        if tab in self._tabs:
            self._tabs.remove(tab)
        self._pinned.discard(tab)
        self._tabwidget.removeTab(index)
        # `removeTab` only detaches the page -- it never deletes it, and nothing
        # on the Python side collects it either: a tab's own child widgets hold
        # references back to the `DiiveTab` from C++ (a `CopyPythonButton` keeps
        # `self._code` in the button's `__dict__`, and every `lambda: self._x()`
        # connected to a child's signal lives in the connection), and Python's
        # collector cannot see through Qt's C++ side to break that cycle. So the
        # closed tab's whole widget tree stays alive for the rest of the session
        # -- measured 511 widgets per open/close of the flux-chain tab, never
        # released -- and `app.setStyleSheet` re-polishes every one of them on
        # each theme change. Deleting the page here is what actually frees them.
        widget.setParent(None)
        widget.deleteLater()
        self._mark_modified()
        if self._tabwidget.count() == 0:
            return
        target = max(0, index - 1)
        if self._tabwidget.tabText(target) == "Log":
            target = 0  # Overview
        self._tabwidget.setCurrentIndex(target)

    def _make_close_button(self) -> QToolButton:
        """A small, clearly visible "×" close button for a tab."""
        from diive.gui.icons import close_icon
        btn = QToolButton()
        btn.setObjectName("tabclose")
        btn.setAutoRaise(True)
        btn.setIcon(close_icon())
        btn.setIconSize(QSize(12, 12))
        btn.setFixedSize(18, 18)
        btn.setToolTip("Close tab")
        # Bound method, not `lambda: self._close_widget(widget)`: the button is
        # owned by the tab bar (a child of this window), so a lambda capturing
        # `self` would be held inside the C++ connection and keep the whole
        # window alive forever (see `_menu_tab_action`). The tab is looked up
        # from the sender instead.
        btn.clicked.connect(self._on_close_button)
        return btn

    def _on_close_button(self, _checked: bool = False) -> None:
        """Close the tab whose close button was clicked."""
        bar = self._tabwidget.tabBar()
        btn = self.sender()
        for i in range(bar.count()):
            if bar.tabButton(i, QTabBar.ButtonPosition.RightSide) is btn:
                self._on_tab_close(i)
                return

    def _close_widget(self, widget) -> None:
        """Close the tab currently hosting `widget` (its index may have moved)."""
        idx = self._tabwidget.indexOf(widget)
        if idx >= 0:
            self._on_tab_close(idx)

    def _tab_context_menu(self, pos) -> None:
        """Right-click a tab to pin/unpin it (freeze/follow the dataset)."""
        bar = self._tabwidget.tabBar()
        index = bar.tabAt(pos)
        if index < 0:
            return
        widget = self._tabwidget.widget(index)
        # Only menu tabs are pinnable; the always-on Overview/Log stay live.
        tab = next((t for t in self._menu_tab_list if t.widget() is widget), None)
        if tab is None:
            return
        menu = studio_menu(self)
        pinned = tab in self._pinned
        label = "Unpin tab (follow data)" if pinned else "Pin tab (freeze data)"
        # The menu is parented to this window, so its action outlives the click;
        # the tab travels on the action's `data()` and the slot is a bound method
        # (a `self`-capturing lambda would pin the window — see
        # `_menu_tab_action`).
        act = menu.addAction(label)
        act.setData(tab)
        act.triggered.connect(self._on_toggle_pin_action)
        menu.exec(bar.mapToGlobal(pos))

    def _on_toggle_pin_action(self, _checked: bool = False) -> None:
        """Pin/unpin the tab carried by the sending action's `data()`."""
        act = self.sender()
        if act is not None:
            self._toggle_pin(act.data())

    def _toggle_pin(self, tab) -> None:
        """Freeze a tab on its current dataset, or unfreeze and re-sync it.

        Only menu tabs are pinnable; Overview/Log are always live.
        """
        if tab not in self._menu_tab_list:
            return
        if tab in self._pinned:
            self._pinned.discard(tab)
            if self._data is not None:  # catch up to the current dataset
                self._deliver(tab)
        else:
            # A stale tab freezes on the data it would show now, as it did when
            # every push reached it.
            if getattr(tab, "_data_stale", False) and self._data is not None:
                tab._data_stale = False
                tab.on_data_loaded(self._data_for(tab), self._created)
            self._pinned.add(tab)
        self._refresh_tab_icon(tab)
        self._mark_modified()

    def _refresh_tab_icon(self, tab) -> None:
        """Pinned tabs show a pin glyph; otherwise restore the favicon (Studio)."""
        index = self._tabwidget.indexOf(tab.widget())
        if index < 0:
            return
        if tab in self._pinned:
            from diive.gui.icons import pin_icon
            self._tabwidget.setTabIcon(index, pin_icon())
        elif self._studio_tabs:
            from diive.gui.icons import menu_icon
            label = getattr(tab, "_menu_label", None) or tab.title
            self._tabwidget.setTabIcon(index, menu_icon(label))
        else:
            self._tabwidget.setTabIcon(index, QIcon())

    def eventFilter(self, obj, event):
        """Record the mouse button of a tab-bar double-click so `_rename_tab`
        can act on left double-clicks only (Qt's signal carries no button)."""
        if (obj is self._tabwidget.tabBar()
                and event.type() == QEvent.Type.MouseButtonDblClick):
            self._last_tab_dblclick_left = (
                event.button() == Qt.MouseButton.LeftButton)
        return super().eventFilter(obj, event)

    def _rename_tab(self, index: int) -> None:
        """Rename a tab on a left double-click (changes the display label only).

        The always-on Overview/Log tabs are not renamable.
        """
        if index < 0 or not self._last_tab_dblclick_left:
            return
        if self._tabwidget.widget(index) in self._system_widgets:
            return  # always-on Overview/Log: not renamable
        new, ok = QInputDialog.getText(
            self, "Rename tab", "Tab name:", text=self._tabwidget.tabText(index))
        if ok and new.strip():
            self._tabwidget.setTabText(index, new.strip())
            self._mark_modified()

    def _add_features(self, new_df, confirm_overwrite: bool = True) -> None:
        """Merge engineered features into the dataset and re-push to tabs.

        Features merge into `_full_data` (the full record), so they survive a
        later range reset; rows outside a computed feature's range align to NaN.
        The active range is then re-derived so tabs see the new columns.

        Every tab's Add goes through here, so this is the one place that asks
        before a new column replaces an existing one of the same name (a typed
        name, a default such as ``SW_IN_POT``, or a tab re-adding its own
        earlier output). Cancel adds nothing. `confirm_overwrite=False` is for
        callers that already asked (Add timestamp column).
        """
        if new_df is None or new_df.empty or self._full_data is None:
            return
        if confirm_overwrite and not self._confirm_replace(
                [str(c) for c in new_df.columns if str(c) in self._full_data.columns]):
            info("Nothing added: existing variables kept")
            # The emitting tab reads this after its emit returns and keeps its
            # Add button and status line (DiiveTab._emit_features).
            new_df.attrs[ADD_DECLINED_KEY] = True
            return
        # Rebind instead of mutating in place (`assign` aligns on index just the
        # same): with no active range `_data` *is* `_full_data`, the very frame
        # already pushed to every tab, so an in-place column write leaked new
        # columns into pinned tabs that `_push_data` deliberately skips. Column
        # drops rebind too, so the freeze now holds in both directions.
        self._full_data = self._full_data.assign(
            **{str(c): new_df[c] for c in new_df.columns})
        self._created |= {str(c) for c in new_df.columns}
        # While a variable subset is active, a freshly created column would be
        # filtered out (it isn't in the subset) and silently invisible — so add
        # it to the subset, mirroring the Overview's new-feature handling.
        if self._var_subset is not None:
            self._var_subset += [str(c) for c in new_df.columns
                                 if str(c) not in self._var_subset]
        # Record provenance the emitting tab attached to the frame (origin,
        # parent, operation, params, tags); stamp the time here (the library
        # model stays free of wall-clock calls). Frames without it are ignored.
        attrs = getattr(new_df, "attrs", {}).get(metadata_store.ATTRS_KEY) \
            if hasattr(new_df, "attrs") else None
        if attrs:
            metadata_store.manager.store.from_attrs(
                attrs, timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"))
            metadata_store.manager.notify()
        self._apply_range()

    def _confirm_replace(self, names: list) -> bool:
        """Ask before new columns replace existing ones. True if nothing clashes
        or the user agrees."""
        if not names:
            return True
        shown = "\n".join(names[:15])
        if len(names) > 15:
            shown += f"\n... and {len(names) - 15} more"
        return QMessageBox.question(
            self, "Replace variables",
            f"The dataset already has {len(names)} variable(s) with these names:\n\n"
            f"{shown}\n\nReplace them with the new values? Cancel adds nothing.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes

    def _add_timestamp_column(self) -> None:
        """Open the Add-timestamp-column dialog and append the derived column.

        Adds a START/MIDDLE/END timestamp (optionally strftime-formatted) as a new
        data column via the library's `format_timestamp`; the index is unchanged.
        The result is merged through `_add_features` so it gets provenance and
        survives a range reset like any engineered column.
        """
        from diive.core.metadata import DERIVED, ATTRS_KEY, provenance_attr
        from diive.gui.widgets.add_timestamp_dialog import AddTimestampColumnDialog
        from diive.times import format_timestamp, validate_timestamp_column_name

        if self._full_data is None or self._full_data.empty:
            QMessageBox.information(self, "Add timestamp column", "No data loaded yet.")
            return
        dlg = AddTimestampColumnDialog(self._full_data, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, convention, fmt = dlg.column_name(), dlg.convention(), dlg.fmt()
        if not name:
            QMessageBox.warning(self, "Add timestamp column", "Please enter a column name.")
            return
        try:
            validate_timestamp_column_name(name, convention)
        except ValueError as err:
            QMessageBox.warning(self, "Add timestamp column", str(err))
            return
        if name in self._full_data.columns and QMessageBox.question(
                self, "Add timestamp column",
                f"Column '{name}' already exists. Overwrite it?") \
                != QMessageBox.StandardButton.Yes:
            return
        try:
            series = format_timestamp(self._full_data, convention=convention, fmt=fmt)
        except Exception as err:
            QMessageBox.critical(self, "Add timestamp column",
                                 f"Could not build the column:\n{err}")
            return
        new_df = series.rename(name).to_frame()
        new_df.attrs[ATTRS_KEY] = {name: provenance_attr(
            origin=DERIVED, operation="Add timestamp column",
            params={"convention": convention, "format": fmt}, tags=["timestamp"])}
        self._add_features(new_df, confirm_overwrite=False)  # asked above

    def _add_event(self) -> None:
        """Open the Add-event dialog and register the event (creates its 0/1
        column + draws it on the plots via `events.manager.changed`)."""
        from diive.gui.widgets.add_event_dialog import AddEventDialog
        if self._full_data is None or self._full_data.empty:
            QMessageBox.information(self, "Add event", "No data loaded yet.")
            return
        dlg = AddEventDialog(self._full_data.index.min(),
                             self._full_data.index.max(), parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            events.manager.add(dlg.make_event())

    def _on_events_changed(self) -> None:
        """React to any event edit: keep the menu toggle in sync and reconcile
        each event's 0/1 flag column against the dataset."""
        self._mark_modified()  # a project saves the events
        self._sync_events_toggle()
        # A column add/edit/delete re-renders the Overview through the data push;
        # a visibility-only toggle changes no column, so refresh it explicitly.
        if not self._sync_event_columns():
            self._refresh_overview_events()

    def _sync_events_toggle(self) -> None:
        """Match the "Show events on plots" menu toggle to the event store."""
        if self._show_events_act.isChecked() != events.manager.visible:
            self._show_events_act.blockSignals(True)
            self._show_events_act.setChecked(events.manager.visible)
            self._show_events_act.blockSignals(False)

    def _on_event_categories_changed(self) -> None:
        """Recolour the Overview's event overlays after a category-palette edit."""
        self._mark_modified()  # the categories are saved with the events
        self._refresh_overview_events()

    def _refresh_overview_events(self) -> None:
        """Redraw the Overview's event overlays, or leave that to its catch-up
        render when it is not the visible tab."""
        overview = self._tabs[0]
        if not hasattr(overview, "refresh_events"):
            return
        if overview.widget() is self._tabwidget.currentWidget():
            overview.refresh_events()
        elif self._data is not None:
            overview._data_stale = True

    def _focus_event_on_overview(self, start, end) -> None:
        """Switch to the Overview and zoom its time axis onto an event window."""
        self._tabwidget.setCurrentIndex(0)
        overview = self._tabs[0]
        if hasattr(overview, "focus_on"):
            overview.focus_on(start, end)

    def _sync_event_columns(self) -> bool:
        """Make the dataset's ``EVENT_*`` columns exactly match the event list.

        Each event becomes a 0/1 column (`dv.events.event_to_flag`); deleted
        events have their column dropped; edits rebuild the affected column. Only
        re-pushes when something actually changed, so a visibility-only toggle is
        cheap. The columns are real data (saved with the project, shown in every
        variable list, taggable), per the requested 'event = yes/no data column'.

        Returns True if any column was added/dropped/rebuilt (so the tabs were
        re-pushed), False otherwise (e.g. a visibility-only toggle).
        """
        if self._full_data is None:
            return False
        # The flags depend only on each event's name, start and end. With those
        # and the frame unchanged since the last sync (writers rebind the frame,
        # never mutate it), the columns still match: a visibility toggle skips
        # rebuilding and comparing every flag.
        key = tuple((ev.name, ev.start, ev.end) for ev in events.manager.events)
        if (self._events_synced is not None and self._events_synced[0] == key
                and self._events_synced[1]() is self._full_data):
            return False
        desired = {}
        for ev in events.manager.events:
            flag = diive.events.event_to_flag(
                ev, self._full_data.index, name=ev.flag_name)
            # Events with the same name (a harvest every year) share one column,
            # so it marks the records of all of them, not only the last one.
            prev = desired.get(ev.flag_name)
            desired[ev.flag_name] = flag if prev is None else prev | flag
        changed = False
        added = []
        # Only drop EVENT_ columns we created (don't touch an EVENT_-named column
        # that arrived as plain data without a backing event).
        for col in list(self._event_columns):
            if col not in desired and col in self._full_data.columns:
                self._full_data = self._full_data.drop(columns=[col])
                self._created.discard(col)
                metadata_store.manager.store.drop(col)
                if self._var_subset is not None and col in self._var_subset:
                    self._var_subset.remove(col)
                changed = True
        # Collected, then assigned in one rebind — an in-place write would reach
        # pinned tabs holding the same frame (see `_add_features`).
        additions = {}
        for col, series in desired.items():
            if col not in self._full_data.columns \
                    or not self._full_data[col].equals(series):
                is_new = col not in self._full_data.columns
                additions[col] = series
                self._created.add(col)
                if is_new:
                    added.append(col)
                    if self._var_subset is not None and col not in self._var_subset:
                        self._var_subset.append(col)
                changed = True
        if additions:
            self._full_data = self._full_data.assign(**additions)
        self._event_columns = set(desired)
        if added:
            metadata_store.manager.store.record_original(
                added, operation="Event flag",
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"))
            metadata_store.manager.notify()
        if changed:
            self._apply_range()
        self._events_synced = (key, weakref.ref(self._full_data))
        return changed

    def _delete_variable(self, name: str) -> None:
        """Drop a column from the dataset (non-destructive to the source file).

        Removes it from the full record and re-derives the active range so every
        tab drops it. The on-disk file is untouched; re-loading restores it.
        """
        if self._full_data is None or name not in self._full_data.columns:
            return
        if QMessageBox.question(
                self, "Delete variable",
                f"Remove '{name}' from the loaded dataset?\n\n"
                "This affects the in-memory data only; the source file is "
                "untouched.") != QMessageBox.StandardButton.Yes:
            return
        self._full_data = self._full_data.drop(columns=[name])
        self._created.discard(name)
        if self._var_subset is not None and name in self._var_subset:
            self._var_subset.remove(name)
        metadata_store.manager.store.drop(name)
        metadata_store.manager.notify()
        self._apply_range()
        success(f"Deleted variable '{name}'")

    def _rename_one_variable(self, name: str) -> None:
        """Prompt for a new name for one variable, then rename it (any tab)."""
        if self._full_data is None or name not in self._full_data.columns:
            return
        new, ok = QInputDialog.getText(
            self, "Rename variable", "New name:", text=name)
        new = new.strip()
        if not ok or not new or new == name:
            return
        if new in self._full_data.columns:
            QMessageBox.warning(
                self, "Rename variable",
                f"A variable named '{new}' already exists.")
            return
        self._rename_variables({name: new})

    def _rename_variables(self, mapping: dict) -> None:
        """Rename columns in the dataset (non-destructive to the source file).

        Renames in the full record, remaps the `created` set and the per-variable
        metadata store (origin/provenance/tags travel with the new name), then
        re-derives the active range so every tab sees the new names.
        """
        if self._full_data is None or not mapping:
            return
        mapping = {o: n for o, n in mapping.items() if o in self._full_data.columns}
        if not mapping:
            return
        # Guard the bulk path the way `_rename_one_variable` guards the single
        # one: a colliding mapping would give the frame duplicate column labels
        # and make the library store reject the rename.
        renamed = [mapping.get(c, c) for c in self._full_data.columns]
        clashes = sorted({c for c in renamed if renamed.count(c) > 1})
        if clashes:
            QMessageBox.warning(
                self, "Rename variables",
                "The rename would produce duplicate variable names:\n\n"
                f"{', '.join(clashes)}")
            return
        # Rename the metadata first: if the store refuses, the data stay as they
        # are, so data and metadata never disagree on the names (L337). A store
        # entry under a target name that is no longer a column is left over from
        # a deleted variable: it has no data to protect, so it gives way.
        store = metadata_store.manager.store
        for new in mapping.values():
            if new not in self._full_data.columns:
                store.drop(new)
        try:
            store.rename(mapping)
        except ValueError as err:
            QMessageBox.warning(self, "Rename variables",
                                f"Could not rename the variables:\n\n{err}")
            return
        self._full_data = self._full_data.rename(columns=mapping)
        self._created = {mapping.get(c, c) for c in self._created}
        if self._var_subset is not None:  # keep renamed vars in the active subset
            self._var_subset = [mapping.get(c, c) for c in self._var_subset]
        metadata_store.manager.notify()
        self._apply_range()
        success(f"Renamed {len(mapping)} variables")

    def _apply_var_subset(self, var_names: list) -> None:
        """Narrow the dataset to the selected variables, app-wide (from the
        'Select variables' tab). Non-destructive: the full record stays in
        `_full_data`, so it's resettable (Data > Reset to all variables). Every
        non-pinned tab sees only the subset; pinned (frozen) tabs are skipped by
        `_push_data` and keep their full dataset."""
        names = [n for n in var_names if self._full_data is not None
                 and n in self._full_data.columns]
        self._var_subset = names or None
        self._apply_range()
        n = len(self._var_subset or [])
        info(f"Showing {n} of {len(self._full_data.columns)} variables")

    def _reset_var_subset(self) -> None:
        """Revert to the full variable list (discard the subselection)."""
        if self._var_subset is None:
            return
        self._var_subset = None
        # Clear the picks of open Select variables tabs too, so they do not show
        # (and a saved project does not keep) the discarded subset (L336).
        for tab in self._menu_tab_list:
            if getattr(tab, "_menu_label", None) == "Select variables"                     and hasattr(tab, "set_active_subset"):
                tab.set_active_subset([])
        self._apply_range()
        success("Reverted to all variables")

    def _load_example(self) -> None:
        if not self._confirm_discard("loading the example data"):
            return
        df = diive.load_exampledata_parquet()
        # The bundled example always opens clean — no persisted tags/notes.
        self._set_data(df, source=_EXAMPLE_SOURCE, persist_metadata=False)

    def _open_file(self) -> None:
        dlg = OpenDataDialog(self, can_add=self._full_data is not None)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.dataframe is None:
            return
        if dlg.load_mode == "add" and self._full_data is not None:
            self._add_dataset(dlg.dataframe, dlg.source_name)
        elif self._confirm_discard("opening the data file"):
            self._set_data(dlg.dataframe, source=dlg.source_name)

    def _add_dataset(self, new_df, source: str) -> None:
        """Merge another loaded dataset into the current one without overwriting.

        "Add to current data" *extends* the record rather than replacing it: the
        timestamp indexes are unioned (so new time periods are appended) and the
        two frames are combined so existing (non-null) values always win — the new
        data only fills timestamps/gaps the current dataset doesn't already cover.
        Nothing existing is overwritten.

        Columns already present are *extended in place* (the extension is recorded
        in their metadata, not flagged NEW); genuinely new columns are added and
        flagged NEW. Loading with a label keeps a second run's columns separate
        (all-new names) for side-by-side comparison; without one, same-named
        variables are simply extended.

        All records of a dataset share one time resolution (L331): data of
        another resolution, or with timestamps off the current time grid, are
        refused and nothing changes. Otherwise the merged record is put on one
        regular grid, so a gap between the two periods becomes empty rows.
        """
        from diive.core.times.times import common_time_grid, continuous_timestamp_freq
        existing = self._full_data
        try:
            freq = common_time_grid(existing.index, new_df.index)
        except ValueError as err:
            self._refuse_add(source, str(err))
            return
        new_cols = [str(c) for c in new_df.columns if str(c) not in existing.columns]
        extended_cols = [str(c) for c in new_df.columns if str(c) in existing.columns]

        # Union the timestamp index so new periods extend the record, then combine
        # so existing values are preserved and the new data only fills new rows /
        # gaps (combine_first: self wins). Keep the original column order (existing
        # first, then the new ones) and the timestamp index name.
        union_index = existing.index.union(new_df.index)
        merged = existing.reindex(union_index).combine_first(new_df.reindex(union_index))
        merged = merged[list(existing.columns) + new_cols]
        merged.index.name = existing.index.name
        if freq is not None and len(union_index) > 1:
            # One regular grid: a gap between the two periods becomes empty rows.
            merged = continuous_timestamp_freq(merged, freq)
        n_new_rows = len(merged) - len(existing.index)
        self._full_data = merged

        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        store = metadata_store.manager.store
        # New columns: seed an 'original' baseline (like a plain load) + flag NEW.
        if new_cols:
            store.record_original(
                new_cols, operation=f"Imported from {source}", timestamp=ts)
            self._created |= set(new_cols)
            # Keep new columns visible under an active subset (mirrors _add_features).
            if self._var_subset is not None:
                self._var_subset += [c for c in new_cols if c not in self._var_subset]
        # Extended columns: don't flag NEW — just document the extension in the
        # variable's metadata (a provenance entry noting the source + added rows).
        for col in extended_cols:
            store.record_derived(
                col, operation=f"Extended with data from {source}",
                params={"new_rows": int(n_new_rows)}, timestamp=ts)
        metadata_store.manager.notify()
        self._apply_range()

        parts = []
        if extended_cols:
            parts.append(f"extended {len(extended_cols)} variable(s)")
        if new_cols:
            parts.append(f"added {len(new_cols)} new variable(s)")
        if n_new_rows:
            parts.append(f"+{n_new_rows:,} new timestamps")
        success(f"Merged {source}: " + (", ".join(parts) if parts else "no changes"))

    def _refuse_add(self, source: str, message: str) -> None:
        """Tell the user why "Add to current data" left the dataset unchanged."""
        warn(f"Not added: {source}. The data do not match the time resolution "
             "or time grid of the current data.")
        QMessageBox.warning(self, "Add to current data", message)

    def _warn_mixed_resolution(self, index) -> None:
        """Say once when an opened dataset mixes time resolutions. Projects
        saved by earlier versions can hold such data, and the steps that put
        records on a regular grid (Stepwise screening, Feature engineering,
        heatmaps) drop the records of the other resolution. The data stay as
        they are."""
        from diive.core.times.times import describe_time_resolution, detect_freq_groups
        if len(index) < 3 or getattr(index, "freq", None) is not None:
            return
        groups = detect_freq_groups(index).dropna()
        if groups.nunique() > 1:
            warn("This dataset mixes time resolutions: "
                 f"{describe_time_resolution(index)}. Stepwise screening, "
                 "Feature engineering and heatmaps drop the records that are not "
                 "on the time grid of the most common resolution.")

    def _save_file(self) -> None:
        """Export the current dataset as a diive-format parquet or CSV file."""
        if self._data is None:
            QMessageBox.information(self, "Export data", "No data loaded yet.")
            return
        # Need a valid timestamp index name; ask if the current one isn't valid.
        ts_name = self._data.index.name
        if ts_name not in ALLOWED_TIMESTAMP_NAMES:
            ts_name, ok = QInputDialog.getItem(
                self, "Timestamp name",
                "Name the timestamp index (what the timestamp marks):",
                ALLOWED_TIMESTAMP_NAMES, 1, False)
            if not ok:
                return
        path, selected = QFileDialog.getSaveFileName(
            self, "Export data", "data.parquet",
            "Parquet (*.parquet);;CSV (*.csv)")
        if not path:
            return
        p = Path(path)
        # The chosen filter wins, but honour an explicit extension the user typed.
        is_csv = (p.suffix.lower() == ".csv"
                  or (p.suffix.lower() != ".parquet" and "csv" in selected.lower()))
        if is_csv and p.suffix.lower() != ".csv":
            p = p.with_suffix(".csv")
        name = f"{p.stem}{'.csv' if is_csv else '.parquet'}"
        # Written on the worker thread. `_data` is passed as is: writers rebind
        # the dataset rather than mutate it (see `_add_features`), so the file
        # gets the data as it was when Export was chosen.
        self._run_io(f"Exporting {name}…", _export_data,
                     (self._data, p, ts_name, is_csv),
                     on_done=partial(self._on_exported, name),
                     on_failed=self._on_export_failed)

    def _on_exported(self, name: str, _result=None) -> None:
        success(f"Exported {name}")

    def _on_export_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Export failed", f"Could not export:\n{message}")

    # --- file jobs (read/write on a worker thread) -----------------------
    def _run_io(self, busy: str, fn, args: tuple, on_done, on_failed) -> bool:
        """Run the file read/write `fn(*args)` on the worker thread.

        Only the file access runs there. `on_done(result)` or
        `on_failed(message)` then runs on the GUI thread, which is where every
        state change happens. While the job runs, the load/save menu entries are
        disabled and the header shows `busy`. Returns False, starting nothing,
        if a job is already running.
        """
        if self._io.is_running:
            return False
        self._io_then = (on_done, on_failed)
        self._set_io_busy(busy)
        self._io.run(fn, *args)
        return True

    def _on_io_done(self, result) -> None:
        on_done, _ = self._io_then
        self._io_then = None
        self._set_io_busy(None)
        on_done(result)

    def _on_io_failed(self, message: str) -> None:
        _, on_failed = self._io_then
        self._io_then = None
        self._set_io_busy(None)
        on_failed(message)

    def _set_io_busy(self, text: str | None) -> None:
        """Busy cursor + a note in the header while a file job runs."""
        for action in self._io_actions:
            action.setEnabled(text is None)
        if text is not None:
            QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        else:
            QApplication.restoreOverrideCursor()
        if self._header is not None:
            title = self.windowTitle()
            self._header.set_title(f"{title} — {text}" if text else title)

    def _wait_for_io(self) -> None:
        """Return once the file job in flight, if any, has been handled.

        Pumps events, holding back user input, at the caller's loop level. Not
        a nested `QEventLoop`: at level 0 (tests) that would also run pending
        `deleteLater`s, which the rest of the code never sees happen there. It
        polls rather than passing `WaitForMoreEvents`: with that flag a full
        test run once hung for good in a test waiting here.
        Used before the window closes, so a save is never cut off by the process
        exiting, and by tests that start a job and then check its result.
        """
        while self._io.is_running:
            QApplication.processEvents(
                QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            time.sleep(0.005)

    # --- projects ------------------------------------------------------
    def _save_project(self) -> None:
        """Ctrl+S: update the open project in place, or prompt if none is open."""
        if self._project_dir is not None:
            self._write_project_async(self._project_dir, self._project_name)
        else:
            self._save_project_as()

    def _save_project_as(self) -> bool:
        """Pick a name + location and write a new diive project folder.

        Returns True if the write started (it finishes on the worker thread).
        """
        from diive.core.io.project import is_project, project_name_to_dirname
        from diive.gui.widgets.save_project_dialog import SaveProjectDialog
        if self._full_data is None:
            QMessageBox.information(self, "Save project", "No data loaded yet.")
            return False
        default_name = self._project_name or (self._source or "project").split(".")[0]
        dlg = SaveProjectDialog(default_name, self._last_project_dir, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        name, location = dlg.values()
        folder = Path(location) / project_name_to_dirname(name)
        if folder.exists() and not is_project(folder):
            QMessageBox.warning(
                self, "Save project",
                f"'{folder.name}' already exists and is not a diive project.")
            return False
        if folder.exists() and QMessageBox.question(
                self, "Save project",
                f"Overwrite the existing project '{folder.name}'?") \
                != QMessageBox.StandardButton.Yes:
            return False
        self._last_project_dir = location
        return self._write_project_async(folder, name, adopt=True)

    def _log_tab(self):
        """The always-on Log tab, located by type (order-independent)."""
        from diive.gui.tabs.log import LogTab
        return next((t for t in self._tabs if isinstance(t, LogTab)), None)

    def _project_snapshot(self, name: str):
        """The current data + metadata + site/range/tabs as a `DiiveProject`.

        Built on the GUI thread. The metadata is deep-copied so a save running on
        the worker writes this moment's state even if the user edits on. The
        data needs no copy: writers rebind `_full_data` rather than mutate it
        (see `_add_features`).
        """
        from diive.core.io.project import DiiveProject
        extras = {
            "site": site.manager.as_dict(),
            "events": events.manager.as_dict(),
            "database": db.manager.as_dict(),  # path only, never the token
            "range": ([self._range[0].isoformat(), self._range[1].isoformat()]
                      if self._range else None),
            "var_subset": list(self._var_subset) if self._var_subset else None,
            "created_columns": sorted(str(c) for c in self._created),
            "source": self._source,
            "saved": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "tabs": self._open_tabs_state(),  # reopen the same workspace on load
            "overview": self._tabs[0].save_state(),  # selected variable
            "active_tab": self._tabwidget.tabText(self._tabwidget.currentIndex()),
            "log": self._log_tab().save_state() if self._log_tab() else None,
        }
        return DiiveProject(
            name=name, data=self._full_data,
            metadata=copy.deepcopy(metadata_store.manager.store), extras=extras)

    def _write_project(self, folder, name: str) -> bool:
        """Write the current state into `folder`, blocking until done.

        For callers that need the file on disk straight away (tests, scripts);
        the File menu saves through `_write_project_async`.
        """
        from diive.core.io.project import save_project
        project = self._project_snapshot(name)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            save_project(folder, project)
        except Exception as err:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Save failed", f"Could not save project:\n{err}")
            return False
        QApplication.restoreOverrideCursor()
        self._mark_clean(project.metadata.user_data())
        success(f"Saved project '{name}'")
        return True

    def _write_project_async(self, folder, name: str, adopt: bool = False) -> bool:
        """Save the project with the file write on the worker thread.

        `adopt` (Save as) makes the saved folder the open project, once the
        write has succeeded.
        """
        from diive.core.io.project import save_project
        project = self._project_snapshot(name)
        # What the file will hold: the change count and tags/notes of this
        # moment. Edits made while the worker writes keep the window modified.
        saved_state = (self._edit_count, project.metadata.user_data())
        return self._run_io(
            f"Saving project '{name}'…", save_project, (folder, project),
            on_done=partial(self._on_project_saved, Path(folder), name, adopt,
                            saved_state),
            on_failed=self._on_project_save_failed)

    def _on_project_saved(self, folder: Path, name: str, adopt: bool,
                          saved_state: tuple, _result=None) -> None:
        self._last_save_ok = True
        edit_count, user_data = saved_state
        unchanged = edit_count == self._edit_count
        if adopt:
            self._project_dir, self._project_name = folder, name
            self._last_project = str(folder)
            self._source = name
            self._apply_range()  # refresh title with the project name
        if unchanged:
            self._mark_clean(user_data)
        success(f"Saved project '{name}'")

    def _on_project_save_failed(self, message: str) -> None:
        self._last_save_ok = False
        QMessageBox.critical(self, "Save failed", f"Could not save project:\n{message}")

    def _initial_load(self, on_finished=None) -> None:
        """Startup load: reopen the last project if it still exists, else the
        bundled example data.

        Without `on_finished` (the constructor's autoload, used by tests) this
        blocks until the data is shown. With it (the real launch) the file is
        read on the worker thread so the splash keeps spinning, and
        `on_finished()` runs once the data is in place.
        """
        from diive.core.io.project import is_project
        last = self._last_project
        last = last if last and is_project(last) else None
        if on_finished is None:
            if last and self._load_project_folder(last, announce=False):
                return
            self._load_example()
            return
        self._startup_done = on_finished
        self._run_io("Loading…", _read_startup_data, (last,),
                     on_done=partial(self._on_startup_read, last),
                     on_failed=self._on_startup_failed)

    def _on_startup_read(self, folder, result) -> None:
        kind, payload = result
        try:
            if kind == "project":
                self._apply_project(folder, payload)
            else:
                # The bundled example always opens clean — no persisted tags/notes.
                self._set_data(payload, source=_EXAMPLE_SOURCE, persist_metadata=False)
        finally:
            self._finish_startup_load()

    def _on_startup_failed(self, message: str) -> None:
        self._finish_startup_load()
        QMessageBox.critical(self, "Load failed",
                             f"Could not load the startup data:\n{message}")

    def _finish_startup_load(self) -> None:
        done, self._startup_done = self._startup_done, None
        if done is not None:
            done()

    def _open_project(self) -> None:
        """Pick a diive project folder and open it (read on the worker thread)."""
        from diive.core.io.project import is_project, load_project
        start = self._last_project_dir or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Open diive project", start)
        if not folder:
            return
        if not is_project(folder):
            QMessageBox.warning(
                self, "Open project",
                "That folder is not a diive project (no '__diive__' marker).")
            return
        if not self._confirm_discard("opening another project"):
            return
        self._run_io(f"Opening project '{Path(folder).name}'…", load_project, (folder,),
                     on_done=partial(self._apply_project, folder),
                     on_failed=self._on_project_open_failed)

    def _open_run_result(self) -> None:
        """Pick a result folder of ``diive fluxchain run`` and show it in the run viewer."""
        from diive.gui.runviewer import RunViewer
        start = self._last_project_dir or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Open run result", start)
        if not folder:
            return
        # One viewer window, kept here so it is not garbage-collected
        if self._run_viewer is None:
            self._run_viewer = RunViewer()
            self._run_viewer.openInGui.connect(self.open_run_level)
        if self._run_viewer.open_folder(folder):
            self._run_viewer.show()
            self._run_viewer.raise_()
            self._run_viewer.activateWindow()

    def open_run_level(self, frame, source: str, site_details: dict) -> None:
        """Show the data of one level of a ``diive fluxchain run`` result (from the run
        viewer's Open in the GUI). The site details of the run replace the
        current ones, as when a project opens."""
        if not self._confirm_discard("opening the run result data"):
            return
        if site_details:
            site.manager.load_dict(site_details)
            site.manager.changed.emit()
        # Clean: a run result is made again by the next run, so keep no tags/notes for it
        self._set_data(frame, source=source, persist_metadata=False)
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _on_project_open_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Open failed", f"Could not open project:\n{message}")

    def _load_project_folder(self, folder, announce: bool = True) -> bool:
        """Load a project from `folder`, blocking until it is shown.

        `announce=False` suppresses the error dialog and just reports failure so
        the caller can fall back to the example data. The File menu opens
        projects through `_open_project`, which reads on the worker thread.
        """
        from diive.core.io.project import load_project
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            project = load_project(folder)  # do the risky read before mutating state
        except Exception as err:
            QApplication.restoreOverrideCursor()
            if announce:
                QMessageBox.critical(self, "Open failed",
                                     f"Could not open project:\n{err}")
            return False
        QApplication.restoreOverrideCursor()
        self._apply_project(folder, project)
        return True

    def _apply_project(self, folder, project) -> None:
        """Restore data + metadata + site + range + tabs from a read project."""
        # Restore site details first (so day/night-aware tabs see them on push).
        site_d = project.extras.get("site")
        if site_d:
            site.manager.load_dict(site_d)
            site.manager.changed.emit()
        # Clear the current workspace before loading, so the project's saved tabs
        # replace it (and stale tabs don't get the incoming data push).
        self._close_all_menu_tabs()
        # After the tabs are closed, so a reopened Database connection tab shows it.
        db.manager.load_dict(project.extras.get("database") or {})
        # Restore the project's events *before* the data swap: `_set_data` builds
        # every event's 0/1 column on the incoming index, so loading them after it
        # first materialised the outgoing session's events on the new data and
        # then replaced them. Signals are blocked so this load can't sync columns
        # onto the outgoing dataset; `changed` is re-emitted below (once the data
        # is in place) for the menu toggle and the Overview overlays.
        events.manager.blockSignals(True)
        try:
            events.manager.load_dict(project.extras.get("events") or {})
        finally:
            events.manager.blockSignals(False)
        # Load the data clean (no config tags), then overlay the project's full
        # metadata (origin/parent/provenance/tags/notes) authoritatively.
        self._set_data(project.data, source=project.name, persist_metadata=False)
        metadata_store.manager.store.load_dict(project.metadata.to_dict())
        self._created = {str(c) for c in project.extras.get("created_columns") or []}
        rng = project.extras.get("range")
        self._range = (pd.Timestamp(rng[0]), pd.Timestamp(rng[1])) if rng else None
        self._var_subset = list(project.extras.get("var_subset") or []) or None
        # The events themselves are already loaded (above, before the data swap);
        # this only announces them to other listeners. Their 0/1 columns were
        # built by `_set_data`, matching the EVENT_ columns the parquet carries,
        # and the `_apply_range` push below redraws the Overview with the
        # overlays. So this window's own handler is left out: it would render
        # the Overview synchronously on top of that push (and its draw flushed
        # the render already queued), three renders for one project open.
        events.manager.changed.disconnect(self._on_events_changed)
        try:
            events.manager.changed.emit()
        finally:
            events.manager.changed.connect(self._on_events_changed)
        self._sync_events_toggle()
        self._project_dir, self._project_name = Path(folder), project.name
        self._last_project_dir = str(Path(folder).parent)
        self._last_project = str(Path(folder))
        self._apply_range()  # re-push with restored created-columns + range
        metadata_store.manager.notify()
        # Overview's selected variable, then the saved workspace tabs.
        try:
            self._tabs[0].restore_state(project.extras.get("overview") or {})
        except Exception:
            pass
        self._restore_tabs(project.extras.get("tabs"))  # reopens tabs; lands on Overview
        log_tab = self._log_tab()
        if log_tab is not None:
            try:
                log_tab.restore_state(project.extras.get("log") or {})
            except Exception:
                pass
        self._restore_active_tab(project.extras.get("active_tab"))
        self._mark_clean()  # the restore above marked changes: none are new
        success(f"Opened project '{project.name}'")
        # After the log restore above, which replaces the log text.
        self._warn_mixed_resolution(project.data.index)

    def _restore_active_tab(self, title) -> None:
        """Focus the tab the user had active when the project was saved."""
        if not title:
            return
        for i in range(self._tabwidget.count()):
            if self._tabwidget.tabText(i) == title:
                self._tabwidget.setCurrentIndex(i)
                return

    def _user_manual(self) -> None:
        """Open the styled HTML manual in the default browser.

        ``MANUAL.html`` is a generated artifact (git ignores ``*.html``), so when
        running from source it can be missing or stale relative to ``MANUAL.md``.
        Regenerate it on demand from the Markdown source of truth before opening,
        so the menu always lands on the styled HTML. Only fall back to the
        GitHub-hosted Markdown when no source is available to render (e.g. a
        partial install)."""
        import sys

        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl

        candidates = [Path(__file__).with_name("MANUAL.html")]
        # Frozen (PyInstaller) builds: bundled data lives under _MEIPASS, where
        # the module's notional __file__ may not resolve.
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "diive" / "gui" / "MANUAL.html")

        # Running from source: (re)build the HTML when it's missing or older than
        # the Markdown. The renderer is dependency-free (stdlib only).
        try:
            from diive.gui import build_manual

            md, html_out = build_manual.MD_PATH, build_manual.HTML_PATH
            if md.is_file() and (
                    not html_out.is_file()
                    or html_out.stat().st_mtime < md.stat().st_mtime):
                html_out.write_text(
                    build_manual.build(md.read_text(encoding="utf-8")),
                    encoding="utf-8")
        except Exception:
            pass  # fall through to a bundled HTML or the GitHub Markdown

        for html in candidates:
            if html.is_file():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(html)))
                return
        QDesktopServices.openUrl(
            QUrl("https://github.com/holukas/diive/blob/main/diive/gui/MANUAL.md"))

    def _changelog(self) -> None:
        """Open the repo changelog (GitHub) in the default browser."""
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl

        QDesktopServices.openUrl(
            QUrl("https://github.com/holukas/diive/blob/main/CHANGELOG.md"))

    def _view_on_github(self) -> None:
        """Open the source repository in the default browser."""
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl

        QDesktopServices.openUrl(QUrl("https://github.com/holukas/diive"))

    def _report_issue(self) -> None:
        """Open the GitHub issue tracker in the default browser."""
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl

        QDesktopServices.openUrl(QUrl("https://github.com/holukas/diive/issues"))

    def _view_on_pypi(self) -> None:
        """Open the PyPI project page in the default browser."""
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl

        QDesktopServices.openUrl(QUrl("https://pypi.org/project/diive/"))

    def _about(self) -> None:
        # Reuse the startup splash artwork as the About dialog.
        from diive.gui.splash import show_about
        show_about(self)

    def closeEvent(self, event) -> None:
        """Ask to save unsaved changes, then persist preferences (theme, window
        geometry, last filetype) on exit. Cancel keeps the window open."""
        from diive.gui.widgets import open_data_dialog as odd
        # Let a running save finish (and its outcome register) before the
        # window and, at app exit, the worker's daemon thread go away.
        self._wait_for_io()
        self._wait_for_preimport()  # no interpreter exit in the middle of an import
        if not self._confirm_discard("closing"):
            event.ignore()
            return
        if self._run_viewer is not None:  # else it keeps the app running
            self._run_viewer.close()
        for signal in (metadata_store.manager.changed, site.manager.changed):
            try:
                signal.disconnect(self._mark_modified)
            except (RuntimeError, TypeError):
                pass
        # Stop reacting to the app-wide event store once closed (the singleton
        # outlives the window; a stale window must not react to later edits).
        try:
            events.manager.changed.disconnect(self._on_events_changed)
        except (RuntimeError, TypeError):
            pass
        try:
            events.manager.categories_changed.disconnect(
                self._on_event_categories_changed)
        except (RuntimeError, TypeError):
            pass
        try:
            events.manager.focus_requested.disconnect(
                self._focus_event_on_overview)
        except (RuntimeError, TypeError):
            pass
        # Fold the current dataset's user edits into the namespaced blob before
        # writing. Only user content (tags, notes) persists, keyed by dataset;
        # provenance/origin regenerate per session as operations run.
        if self._dataset_key is not None:
            self._saved_metadata[self._dataset_key] = \
                metadata_store.manager.store.user_data()
        config.save_config({
            "theme": theme.manager.as_dict(),
            "site": site.manager.as_dict(),
            "events": events.manager.as_dict(),
            "geometry": bytes(self.saveGeometry().toBase64()).decode("ascii"),
            "last_filetype": odd._last_choice,
            "variable_metadata": self._saved_metadata,
            "last_project_dir": self._last_project_dir,
            "last_project": self._last_project,
        })
        super().closeEvent(event)


def _restore_preferences(cfg: dict) -> None:
    """Load the saved site details, events and last file type (not the theme)."""
    site.manager.load_dict(cfg.get("site", {}))
    events.manager.load_dict(cfg.get("events", {}))
    from diive.gui.widgets import open_data_dialog as odd
    odd._last_choice = cfg.get("last_filetype")


def new_main_window() -> MainWindow:
    """Build and show a main window without data, as ``run`` does but without
    the startup load. The run viewer started alone (``diive fluxchain view``) uses it.
    The QApplication must exist and have the theme applied."""
    cfg = config.load_config()
    _restore_preferences(cfg)
    window = MainWindow(cfg, autoload=False)
    window.show_filling_workarea()
    return window


def run(app: QApplication | None = None, splash=None) -> int:
    """Boot the QApplication, show the main window, run the event loop.

    `launch` passes an `app` and an already painted `splash` so the splash
    appears before this module is imported; called bare, both are made here.
    """
    from diive.gui.splash import create_splash, show_message
    if app is None:
        from diive.gui import _create_application
        app = _create_application()
    if splash is None:
        splash = create_splash(app)
        splash.show()
    icon = app.windowIcon()
    # Stop the shared worker process on quit. Left to itself, Python's exit
    # would wait for a job still running in it before closing.
    app.aboutToQuit.connect(shutdown_process_pool)

    # Restore saved preferences before building the window.
    cfg = config.load_config()
    theme.manager.load_dict(cfg.get("theme", {}))
    theme.manager.apply()
    _restore_preferences(cfg)

    # Splash while the window builds and loads the last project or the example.
    show_message(splash, "Loading…")
    app.processEvents()  # paint the splash before the (blocking) window build

    window = MainWindow(cfg, autoload=False)  # build the UI now; load data deferred
    # Fill the work area (not showMaximized: a frameless maximize covers the
    # taskbar and clips the bottom of the active tab off-screen).
    window.show_filling_workarea()
    splash.raise_()

    # Defer the data load (last project or example) onto the event loop and read
    # the file on the worker thread, so the splash's spinner animates during it
    # instead of freezing behind a blocking load in the constructor. The
    # Overview also defers its first render a tick, so pump a few times to drain
    # those before dropping the splash.
    def _start_load() -> None:
        window._initial_load(on_finished=_finish_startup)

    def _finish_startup() -> None:
        for _ in range(3):
            app.processEvents()
        splash.finish(window)
        # Re-assert the window icon now that the native window exists. A
        # frameless + translucent window's HWND is created in a way that can
        # miss the icon set before show(), so Windows sometimes shows a blank /
        # default taskbar icon. Re-applying once the handle is live fixes it.
        window.setWindowIcon(icon)
        window.start_preimport()

    QTimer.singleShot(0, _start_load)
    return app.exec()
