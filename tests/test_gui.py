"""
TEST_GUI: smoke tests for the PySide6 desktop GUI
=================================================

Headless (offscreen) tests that the GUI builds and its core behaviours work:
tab structure, the shared variable list (filter + pills), multi-instance menu
tabs, live theme edits, the Overview stats, and diive-format parquet saving.

Run: pytest tests/test_gui.py -v
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import gc
import sys
import threading
import time
import traceback

import pandas as pd
import pytest

pytest.importorskip("PySide6")

import shiboken6
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication

import diive as dv


@pytest.fixture(autouse=True)
def slot_exceptions():
    """Fail the test if a Qt-invoked slot raised.

    PySide6 cannot let a Python exception cross back into the C++ signal
    emitter, so it hands the traceback to ``sys.excepthook`` and lets the
    emitting call return normally. Measured on PySide6 6.11.1, that applies to
    every way a test drives a widget: ``setChecked``, ``setCurrentIndex``,
    ``setValue``, ``setText``, ``click`` and a direct ``emit``. Without this
    hook a test can toggle a control whose handler crashes, see no exception,
    and pass -- the assertion after the trigger only proves the *previous*
    render is still on the canvas.

    Worker threads are covered too (``threading.excepthook``): a crash in a
    ``WorkerRunner`` payload otherwise only prints.

    A test that provokes a slot exception on purpose can request this fixture
    and drain the list it yields.
    """
    captured = []

    def _hook(etype, value, tb):
        captured.append("".join(traceback.format_exception(etype, value, tb)))

    def _thread_hook(args):
        if args.exc_type is SystemExit:
            return
        captured.append(
            f"in thread {getattr(args.thread, 'name', '?')!r}:\n"
            + "".join(traceback.format_exception(
                args.exc_type, args.exc_value, args.exc_traceback)))

    prev_hook, prev_thread_hook = sys.excepthook, threading.excepthook
    sys.excepthook, threading.excepthook = _hook, _thread_hook
    try:
        yield captured
    finally:
        sys.excepthook, threading.excepthook = prev_hook, prev_thread_hook
    if captured:
        pytest.fail(
            f"{len(captured)} exception(s) raised inside a Qt slot or worker "
            "thread and swallowed by PySide6:\n\n" + "\n".join(captured),
            pytrace=False)


@pytest.fixture(autouse=True)
def _collect_leftover_tabs():
    """Free the widgets a test leaves behind before the next test starts.

    Many tests build tabs without keeping them, and those tabs often sit in
    reference cycles, so they live on until a later garbage collection. In one
    test order (L385: the flux chain Level 3.1 and 3.2 tests, then the meteo
    screening state test) the leftovers made the run abort inside
    ``processEvents()`` while a worker thread printed into pytest's output
    capture. Collecting here, on the GUI thread, removes them first.
    """
    yield
    QApplication.processEvents()
    gc.collect()


@pytest.fixture(scope="module", autouse=True)
def _no_save_prompt():
    """Answer "Save changes?" with Don't save, so closing, opening or loading
    over unsaved changes never blocks on a dialog nobody clicks. Tests that
    check the question patch ``ask_save_changes`` again for themselves."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("diive.gui.app.ask_save_changes", lambda *a, **k: "discard")
        yield


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(scope="module", autouse=True)
def _worker_process():
    """Stop the shared worker process after this module's tests.

    Tabs with ``use_process`` (Seasonal trend) compute in one worker process
    that stays alive between jobs, so the module pays for spawning it once.
    Nothing stops it in the tests themselves (the app does it on quit), so it
    is stopped here, and no child process may outlive the module.
    """
    yield
    import multiprocessing
    from diive.gui.widgets.worker import shutdown_process_pool
    shutdown_process_pool()
    assert multiprocessing.active_children() == []


@pytest.fixture(scope="module")
def example_year():
    # One year of the example data: 10x fewer rows than the full record, so the
    # heatmap renders in the GUI tests are ~10x cheaper. Loaded/sliced once.
    df = dv.load_exampledata_parquet()
    return dv.times.keep_daterange(df, "2021-01-01", "2021-12-31 23:30")


def _destroy_window(win):
    """Really destroy a MainWindow, so nothing of it outlives the test.

    Every window subscribes to process-wide singletons (theme, metadata, site,
    events, db). Dropping the last Python reference frees nothing -- a child
    event-filter helper (``FramelessResizeHelper._window``) holds a strong
    reference back to the window -- so without this every window the suite
    builds stays alive and subscribed for the whole session, and each singleton
    emit fans out into all of them: dozens of accumulated matplotlib renders
    (which can also segfault). Measured: one ``theme.manager.apply()`` costs 3 s
    against a single window and 21 s behind 30 leaked ones, which is why
    ``test_live_theme_edit``, at position 96 of 121, took 135 s.

    It has to be ``shiboken6.delete`` and not ``deleteLater()``: a deferred-
    delete event posted while no event loop is running is not consumed by
    ``processEvents()``, so the window survived it (measured: ``isValid(win)``
    still True, one more ``MainWindow`` in ``topLevelWidgets()`` per call, and
    ``apply()`` still climbing 0.14 s -> 1.37 s over 6 windows). With the
    immediate delete that cost stays flat.

    The queue is drained *first* because ``VariablePanel.run_with_loading``
    defers its payload with ``QTimer.singleShot(0, ...)`` and a test can end
    with that timer still pending. Destroying the window first leaves the
    callback to fire against deleted widgets during a *later* test
    ("Internal C++ object (VariableList) already deleted"), which
    ``slot_exceptions`` then reports against whichever innocent test happened to
    pump the loop.
    """
    QApplication.processEvents()
    win.close()          # runs closeEvent: drops the event-store connections
    shiboken6.delete(win)
    # Release the retained tab objects too. `MainWindow` deliberately keeps them
    # (their signal slots would otherwise go inert), and a `DiiveTab` is a plain
    # Python object, not a QObject -- so Qt cannot reap its subscriptions to the
    # app-wide singletons when the C++ widgets die, and a tab whose widgets are
    # gone still runs its handler on the *next* test's edit. Measured before this
    # line: a Metadata explorer tab from the previous test crashed in
    # `_refresh_detail` with "Internal C++ object (QVBoxLayout) already deleted".
    # PySide6 keeps only a weak reference to a bound method's instance, so
    # freeing the tabs removes those subscriptions.
    win._tabs.clear()
    win._menu_tab_list.clear()
    win._pinned.clear()
    gc.collect()
    QApplication.processEvents()
    # Finish the deletions the app asked for. GUI code that rebuilds a dynamic
    # panel detaches the old widgets and calls `deleteLater()`, which completes
    # in the running app but never here: the suite has no event loop, and
    # `processEvents()` at loop level 0 does not consume a DeferredDelete event.
    # Worth ~260 of the ~4800 widgets still alive after 31 tests (a
    # `StepEditorDialog` and 21 `_CorrectionRow`s among them); the rest are
    # parentless widgets nothing on the Python side owns, which a test cannot
    # reach.
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def window(app, monkeypatch, example_year):
    # Make the GUI use only one year of example data, including the constructor's
    # auto-load -- patch the loader the main window calls. A fresh copy per call
    # keeps tests isolated (feature engineering mutates the loaded frame).
    import diive
    monkeypatch.setattr(diive, "load_exampledata_parquet", lambda: example_year.copy())
    from diive.gui.app import MainWindow
    win = MainWindow()
    win.show()
    app.processEvents()
    yield win
    _destroy_window(win)
    # Reset the app-wide event store so event state can't leak between tests.
    from diive.gui import events as _events
    _events.manager.events.clear()
    _events.manager.visible = True
    _events.manager.categories = dict(_events.DEFAULT_CATEGORIES)


def _tabs(win):
    tw = win._tabwidget
    return [tw.tabText(i) for i in range(tw.count())]


def _axes_replaced(canvas, previous):
    """True when a real re-render happened since `previous` was captured.

    `MplCanvas.new_axes` clears the whole figure, so every Axes from the earlier
    render is gone afterwards. Needed because a crashed render leaves the *old*
    figure on screen, and a "no error text on the canvas" check cannot tell that
    apart from a successful redraw. Pass the Axes objects themselves (not their
    ids) so a recycled address cannot fake a match.
    """
    return all(ax not in canvas.fig.axes for ax in previous)


def _wait_for_worker(tab, timeout: float = 120.0) -> None:
    """Pump the event loop until the tab's background compute has been drawn.

    Tabs that compute on a `LatestRunner` return from a selection at once and
    draw the result when the worker thread hands it back, so a fixed number of
    `processEvents()` calls no longer guarantees the result is there.
    `is_busy` stays True until the result has been delivered on the GUI thread
    (see `WorkerRunner`), so once it reads False the render has run.
    """
    deadline = time.monotonic() + timeout
    while tab._runner.is_busy:
        if time.monotonic() > deadline:
            raise AssertionError(f"{type(tab).__name__}: worker still busy "
                                 f"after {timeout:.0f} s")
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


def test_default_tabs(window):
    assert _tabs(window) == ["Overview", "Log"]


def test_example_data_autoloaded(window):
    assert window._data is not None
    assert window._data.shape[1] > 0


def test_variable_panel_shared_and_filter(window):
    overview, log = window._tabs[0], window._tabs[1]
    # Overview has a shared VariablePanel populated with all columns.
    from diive.gui.widgets.variable_panel import VariablePanel
    assert isinstance(overview.varpanel, VariablePanel)
    n = overview.varpanel.list.count()
    assert n == window._data.shape[1]
    # Separator-insensitive subsequence filter: 'gpp16' -> GPP_CUT_16_f etc.
    overview.varpanel.search.setText("gpp16")
    window.show()
    QApplication.processEvents()
    visible = [overview.varpanel.list.item(i)
               for i in range(n) if not overview.varpanel.list.item(i).isHidden()]
    assert visible and all("GPP" in it.data(Qt.ItemDataRole.UserRole) for it in visible)


def test_variable_panel_metadata_slot_dies_with_the_panel(app, slot_exceptions):
    """A destroyed VariablePanel must stop reacting to the app-wide metadata store.

    Regression: this connection used to be a lambda. `metadata_store.manager` is a
    process-wide singleton, and Qt severs a connection only when it can see the
    receiver die -- which it can for a bound method of a QObject, but never for a
    lambda. So every closed tab left a dangling slot on the singleton, and the next
    metadata edit anywhere in the app raised "Internal C++ object (QLineEdit)
    already deleted" once per dead panel. PySide6 swallows those, which is why it
    went unnoticed; the whole GUI suite reported 168 of them.
    """
    import gc

    import shiboken6
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from diive.gui import metadata_store
    from diive.gui.widgets.variable_panel import VariablePanel

    host = QWidget()
    layout = QVBoxLayout(host)
    panel = VariablePanel()
    layout.addWidget(panel)
    panel.set_variables(["A", "B"])
    QApplication.processEvents()

    # Force the C++ destruction that closing a tab performs. `deleteLater` is not
    # enough here: a live Python reference keeps the wrapper's C++ side alive.
    shiboken6.delete(host)
    del host, layout
    gc.collect()
    QApplication.processEvents()
    assert not shiboken6.isValid(panel)

    metadata_store.manager.changed.emit()
    QApplication.processEvents()
    # The autouse guard fails the test on a swallowed slot exception anyway; this
    # states the expectation instead of leaving it implied by the absence of one.
    assert slot_exceptions == []


def test_dropped_tab_is_collectable(app, example_year):
    """A `DiiveTab` nobody holds any more must be collected, with its widgets.

    Regression: a tab used to be uncollectable the moment it was built. A
    ``self``-capturing lambda connected to one of its own child widgets was
    enough -- the connection owns the lambda on the C++ side, so the cycle
    tab -> widgets -> connection -> tab has no Python leg for the collector to
    walk, and every tab a test built stayed alive with ~500 widgets behind it.
    (A bound method in a child widget's ``__dict__``, e.g.
    ``CopyPythonButton._provider``, is *not* part of this: PySide6 traverses a
    wrapper's instance dict, so that cycle is collectable -- measured.)
    ``app.setStyleSheet`` re-polishes every live widget, so the leak showed up as
    theme cost: ``theme.manager.apply()`` measured 0.65 s after three build/drop
    cycles of the flux-chain tab against 0.00 s once they are collected.

    Closing a tab in the app hides this -- deleting the C++ children destroys the
    connections that hold the tab -- so the leak only shows when a tab is
    *dropped* rather than closed, which is what this suite does.

    The Events tab is in the list for a second reason: freeing it used to crash
    the interpreter. Its board is rebuilt on every refresh, and ``setWidget``
    destroyed the old one on the C++ side while its Python wrappers lived on;
    collecting those in the same pass that freed the tab put a virtual call
    (``_AddCard.mousePressEvent``) on a half-finalized wrapper -- an access
    violation, not an exception. It only became reachable once the tab was
    collectable at all.
    """
    import gc

    from PySide6.QtCore import QEvent

    from diive.gui.tabs.base import DiiveTab
    from diive.gui.tabs.events import EventsTab
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.tabs.gapfilling import XGBoostGapFillingTab
    from diive.gui.tabs.outliers_zscore import ZScoreOutlierTab
    from diive.gui.tabs.plotting import PlottingTab
    from diive.gui.widgets.plot_settings import TIMESERIES

    df = example_year.copy()
    for factory in (FluxChainTab,
                    XGBoostGapFillingTab,
                    ZScoreOutlierTab,
                    EventsTab,
                    lambda: PlottingTab(TIMESERIES, "Time series")):
        gc.collect()
        before = len(QApplication.allWidgets())
        tab = factory()
        tab.widget()
        tab.on_data_loaded(df, set())
        QApplication.processEvents()
        cls = type(tab)
        del tab
        gc.collect()
        QApplication.processEvents()
        # Finish the deletions the tab asked for while rebuilding a panel; with
        # no event loop a DeferredDelete is never consumed on its own, and the
        # C++ object it holds keeps the tab alive.
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
        live = [o for o in gc.get_objects()
                if isinstance(o, DiiveTab) and type(o) is cls]
        assert not live, (
            f"{cls.__name__} survived being dropped; referrers: "
            f"{[type(r).__name__ for r in gc.get_referrers(live[0])]}")
        del live
        gc.collect()
        assert len(QApplication.allWidgets()) == before, (
            f"{cls.__name__} leaked widgets after being dropped")


#: Garbage a failing `test_dropped_tab_widgets_go_before_gc_clears_them` keeps
#: alive: letting the collector free it would crash the interpreter.
_UNSAFE_GARBAGE: list = []


def test_dropped_tab_widgets_go_before_gc_clears_them(app):
    """A dropped tab's widget tree is deleted before the collector clears it (L399).

    PySide's ``addLayout`` wraps the ``QWidgetItem``/``QSpacerItem`` entries of
    the added layout. When the collector clears such a wrapper while the C++
    item still exists, Python deletes an item its layout still lists, and the
    layout deletes it again later: heap corruption (0xc0000374) inside
    ``gc.collect()``. Two MDS tabs freed in one pass crashed that way, but only
    in some clear orders. ``DiiveTab.__del__`` deletes the tree first, so by
    the time the collector clears the wrappers, every one of them is invalid.
    ``DEBUG_SAVEALL`` stops the pass after the finalizers (nothing is cleared),
    which makes this check independent of the clear order.
    """
    from PySide6.QtWidgets import QLayout, QLayoutItem

    from diive.gui.tabs.gapfilling_mds import MdsGapFillingTab

    def layout_items():
        return [o for o in gc.get_objects()
                if isinstance(o, QLayoutItem) and not isinstance(o, QLayout)]

    gc.collect()
    older = layout_items()  # held, so their ids stay unique
    old_ids = {id(o) for o in older}
    tab = MdsGapFillingTab()
    tab.widget()
    items = [o for o in layout_items() if id(o) not in old_ids]
    del older
    assert items, "expected PySide wrappers of the tab's layout items"
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        del tab
        gc.collect()
    finally:
        gc.set_debug(0)
    garbage = gc.garbage[:]
    gc.garbage.clear()
    live = [o for o in items if shiboken6.isValid(o)]
    if live:
        _UNSAFE_GARBAGE.append((garbage, items))
    assert not live, (
        f"{len(live)} of {len(items)} layout item wrappers still own a live C++ "
        "item when the collector would clear them")
    del garbage, items, live


def test_pill_classification():
    from diive.gui.widgets.variable_delegate import _pill_for
    assert _pill_for("GPP_CUT_REF_f")[0] == "GPP"
    assert _pill_for("NEE_CUT_REF_f")[0] == "NEE"
    assert _pill_for("PPFD")[0] == "PPFD"           # bare PPFD now tags
    assert _pill_for("TA_f")[0] == "TA"             # air temperature
    assert _pill_for("Tair_f")[0] == "TA"
    assert _pill_for("VPD_f")[0] == "VPD"
    assert _pill_for("SWC_FF0_0.15_1")[0] == "SWC"
    # Methane / nitrous oxide / water-vapour fluxes (bare and suffixed).
    assert _pill_for("FCH4")[0] == "FCH4"
    assert _pill_for("FCH4_orig")[0] == "FCH4"
    assert _pill_for("FN2O_f")[0] == "FN2O"
    assert _pill_for("FH2O")[0] == "FH2O"
    assert _pill_for("FC")[0] == "FC"               # FC is not caught by FCH4
    assert _pill_for("RH_f") is None                # unrecognised -> no pill


def test_multi_instance_plot_tabs(window):
    window._open_menu_tab("Heatmap date/time")
    window._open_menu_tab("Heatmap date/time")
    window._open_menu_tab("Time series")
    assert "Heatmap date/time 1" in _tabs(window)
    assert "Heatmap date/time 2" in _tabs(window)
    assert "Time series 1" in _tabs(window)


def test_menu_tabs_are_registered_lazily():
    """Every menu tab is a `LazyTab` in the tabs package and resolves to a tab.

    The string paths are only checked when a tab is opened, so a typo would
    otherwise surface as a menu entry that crashes. The package check matters
    for the frozen build: the PyInstaller spec bundles `diive.gui.tabs` whole,
    because it cannot follow the string imports.
    """
    import pathlib

    from diive.gui.registry import MENU_TAB_CLASSES, TABS_PACKAGE, LazyTab
    from diive.gui.tabs.base import DiiveTab

    for label, factory in MENU_TAB_CLASSES.items():
        assert isinstance(factory, LazyTab), label
        assert factory.module.startswith(TABS_PACKAGE + "."), label
        assert issubclass(factory.load(), DiiveTab), label

    spec = pathlib.Path(__file__).resolve().parent.parent / "packaging" / "diive_gui.spec"
    if spec.exists():
        assert f'collect_submodules("{TABS_PACKAGE}")' in spec.read_text(encoding="utf-8")


def test_gui_app_import_leaves_the_ml_stack_unloaded():
    """Importing the main window must not import the tab modules' heavy deps.

    The registry used to import all ~45 tab modules, which pulled in xgboost,
    scikit-learn, statsmodels and the flux chain before the splash could hide.
    Run in a fresh interpreter: this test session has imported all of them.
    """
    import pathlib
    import subprocess

    heavy = ["xgboost", "sklearn", "statsmodels", "shap", "diive.flux",
             "diive.gapfilling"]
    code = ("import sys, diive.gui.app; "
            f"print([m for m in {heavy!r} if m in sys.modules])")
    root = pathlib.Path(__file__).resolve().parent.parent
    env = dict(os.environ, PYTHONPATH=str(root))
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=root,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_close_tab_focuses_previous_not_log(window):
    tw = window._tabwidget
    # Layout: Overview(0), Log(1), then menu tabs appended after.
    window._open_menu_tab("Heatmap date/time")  # index 2
    window._open_menu_tab("Time series")        # index 3
    assert _tabs(window) == ["Overview", "Log", "Heatmap date/time 1", "Time series 1"]

    # Closing the last tab falls back to the tab on its left (the heatmap).
    tw.setCurrentIndex(3)
    window._on_tab_close(3)
    assert tw.tabText(tw.currentIndex()) == "Heatmap date/time 1"

    # Closing the only remaining menu tab would land on Log -> redirect to Overview.
    window._on_tab_close(2)
    assert tw.tabText(tw.currentIndex()) == "Overview"


def test_tabs_movable_renamable_and_close_buttons(window):
    tw = window._tabwidget
    bar = tw.tabBar()
    from PySide6.QtWidgets import QTabBar
    right = QTabBar.ButtonPosition.RightSide
    # Drag-to-reorder is enabled.
    assert tw.isMovable()
    # Always-on Overview/Log have no close button (they stay open).
    for i in range(tw.count()):
        assert bar.tabButton(i, right) is None

    # A menu tab gets a (custom, visible) close button.
    window._open_menu_tab("Time series")
    idx = tw.currentIndex()
    assert bar.tabButton(idx, right) is not None

    # Rename changes the display label only.
    tw.setTabText(idx, "My series")  # what _rename_tab does after the dialog
    assert tw.tabText(idx) == "My series"

    # The custom button closes its tab regardless of current order.
    n_before = tw.count()
    bar.tabButton(idx, right).click()
    assert tw.count() == n_before - 1
    assert "Overview" in _tabs(window) and "Log" in _tabs(window)


def test_plot_settings_live_render(window):
    from diive.gui.widgets.plot_settings import HEATMAP, PlotSettingsPanel
    window._open_menu_tab("Heatmap date/time")
    tab = window._menu_tab_list[-1]
    # Settings panel is present and exposes the heatmap parameter set.
    assert isinstance(tab.settings, PlotSettingsPanel)
    vals = tab.settings.values()
    assert {"cmap", "vmin", "vmax", "ax_orientation"} <= set(vals)
    assert tab._panels  # default variable rendered

    def _fallback(tab):
        # _draw_one writes a "Cannot plot ..." text into the axes on failure.
        return [t for ax in tab.canvas.fig.axes for t in ax.texts
                if "Cannot plot" in t.get_text()]

    # Update plot is disabled until a setting changes (nothing pending after the
    # initial render), enabled by an edit, and disabled again after applying.
    assert tab.update_btn.isEnabled() is False
    # Toggle a spread of non-default settings; params apply only on "Update
    # plot", after which the heatmap must still draw (no error-fallback text).
    tab.settings.cmap.setCurrentText("viridis")
    tab.settings.orientation.setCurrentText("horizontal")
    tab.settings.vmin.setText("-5")
    tab.settings.vmax.setText("5")
    tab.settings.cb_extend.setCurrentText("both")
    tab.settings.fmt_axlabel_fs.setValue(8)
    assert tab.update_btn.isEnabled() is True  # an edit marked it dirty
    tab.update_btn.click()
    QApplication.processEvents()
    assert tab.settings.values()["cmap"] == "viridis"
    assert not _fallback(tab)
    assert tab.update_btn.isEnabled() is False  # cleared after applying
    # Flipping orientation must not leave the view on the old (hours) axis range:
    # the preserved zoom only re-applies when it overlaps the new data, so the
    # date-axis heatmap stays in view (previously it scrolled off -> empty plot).
    # The heatmap is one image (as_image): after the flip its x extent spans the
    # dates and its rows run along the time of day (48 half-hours, far fewer
    # than the dates).
    hax = tab.canvas.fig.axes[0]
    _img = hax.get_images()[0]
    _x0, _x1, _y0, _y1 = _img.get_extent()
    assert (_y0, _y1) == (0.0, 24.0)  # hours on y
    assert _x1 - _x0 > 24  # date numbers on x, not hours
    _rows, _cols = _img.get_array().shape
    assert _rows == 48 and _cols > _rows
    _xl = hax.get_xlim()
    assert min(_xl) <= _x1 and _x0 <= max(_xl)  # data is in view

    # show_values on a short range, which is the only way it is usable: it writes one
    # text label per cell, so a year of half-hourly data means 17 520 artists. Measured
    # on this fixture, ticking it there cost 15.8 s to render and left every later
    # re-layout walking those artists -- opening the next tab went 1.2 s -> 43.1 s, ~58 s
    # of this one test. Three days is 144 cells: legible, and it actually checks that the
    # labels appear, which the year-long version never did (it only checked for the
    # error-fallback text).
    window._range = (pd.Timestamp("2021-06-01"), pd.Timestamp("2021-06-03 23:30"))
    window._apply_range()
    QApplication.processEvents()
    tab.settings.show_values.setChecked(True)
    tab.update_btn.click()
    QApplication.processEvents()
    assert tab.settings.values()["show_values"] is True
    labels = [t for a in tab.canvas.fig.axes for t in a.texts]
    assert 100 < len(labels) < 500, f"expected one label per cell, got {len(labels)}"
    assert any(t.get_text().strip() for t in labels)  # they carry the cell values
    assert not _fallback(tab)
    # Back to the full fixture range for the rest of the test.
    tab.settings.show_values.setChecked(False)
    window._reset_range()
    QApplication.processEvents()

    # Reverse-colormap toggle (heatmap): appends/strips the _r suffix.
    tab.settings.cmap.setCurrentText("viridis")
    tab.settings.reverse_cmap.setChecked(True)
    assert tab.settings.values()["cmap"] == "viridis_r"
    tab.settings.reverse_cmap.setChecked(False)
    assert tab.settings.values()["cmap"] == "viridis"

    window._open_menu_tab("Time series")
    ts = window._menu_tab_list[-1]
    ts_vals = ts.settings.values()
    assert {"linewidth", "alpha", "marker", "drop_gaps", "markersize", "_format",
            "_axes"} <= set(ts_vals)
    assert "title" in ts_vals["_format"]  # chrome now in the shared Format group
    ts.settings.marker.setChecked(True)
    ts.settings.drop_gaps.setChecked(True)
    ts.settings.linewidth.setValue(4.0)
    ts.settings.markersize.setValue(6.0)
    ts.settings.fmt_yunits.setText("umol")
    ts.settings.fmt_title.setText("Custom title")
    ts.update_btn.click()  # params apply on the button, not on edit
    QApplication.processEvents()
    assert not _fallback(ts)
    # Explicit title overrides the variable-name default.
    assert any(a.get_title() == "Custom title" for a in ts.canvas.fig.axes)

    # Colour controls now mark the plot dirty (Update plot enables) -- previously
    # changing the colour / colour-by did not, so the button appeared dead.
    assert ts.update_btn.isEnabled() is False
    ts.settings.color_by.setCurrentText("Tair_f")
    assert ts.update_btn.isEnabled() is True
    ts.update_btn.click()
    QApplication.processEvents()
    assert not _fallback(ts)
    ts.settings.color_by.setCurrentText("(none)")
    ts.update_btn.click()
    QApplication.processEvents()
    ts.settings.line_color.setText("#FF0000")  # swatch/dialog route through this
    assert ts.update_btn.isEnabled() is True

    # GUI-only Axes pass: log Y + a Y limit take effect on the data axis.
    ts.settings.ax_logy.setChecked(True)
    ts.settings.ax_ymin.setText("1")
    ts.settings.ax_ymax.setText("100")
    ts.update_btn.click()
    QApplication.processEvents()
    tax = ts.canvas.fig.axes[0]
    assert tax.get_yscale() == "log"
    assert {round(tax.get_ylim()[0]), round(tax.get_ylim()[1])} == {1, 100}
    assert not _fallback(ts)

    # Year/month heatmap: distinct settings (aggregation + ranks) and renders.
    window._open_menu_tab("Heatmap year/month")
    ym = window._menu_tab_list[-1]
    # Controls carry their library plot() docstring as a tooltip.
    assert "Colormap" in tab.settings.cmap.toolTip()

    vals = ym.settings.values()
    assert {"agg", "ranks", "cmap"} <= set(vals)
    assert vals["cmap"] is None  # default "auto"
    assert ym._panels and not _fallback(ym)
    ym.settings.agg.setCurrentText("sum")
    ym.settings.ranks.setChecked(True)
    ym.settings.orientation.setCurrentText("horizontal")
    prev_axes = list(ym.canvas.fig.axes)
    ym.update_btn.click()
    QApplication.processEvents()
    # The button really re-rendered: the old Axes are gone and a mesh is back.
    # (Without this, a crashed render leaves the first figure standing and the
    # "no error text" check below passes on it.)
    assert _axes_replaced(ym.canvas, prev_axes)
    assert any(c.__class__.__name__ == "QuadMesh"
               for a in ym.canvas.fig.axes for c in a.collections)
    assert ym.settings.values()["agg"] == "sum"
    assert not _fallback(ym)


def test_windrose_tab(app):
    # The wind rose is role-picked (value + wind direction required, colour
    # optional) and polar. The bundled CH-DAV example has no wind direction, so
    # build a synthetic frame carrying one.
    import numpy as np
    import pandas as pd
    from diive.gui.tabs.plotting import PlottingTab
    from diive.gui.widgets.plot_settings import WINDROSE

    idx = pd.date_range("2021-01-01", periods=2000, freq="30min")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "co2_flux": rng.normal(-2, 5, len(idx)),
        "wind_dir": rng.uniform(0, 360, len(idx)),
        "air_temperature": rng.normal(285, 4, len(idx)),
    }, index=idx)

    def _fallback(tab):
        return [t for ax in tab.canvas.fig.axes for t in ax.texts
                if "Cannot plot" in t.get_text()]

    tab = PlottingTab(WINDROSE, "Wind rose")
    tab.widget()
    tab.on_data_loaded(df, set())
    QApplication.processEvents()

    # Settings expose the wind-rose parameter set; defaults are seeded.
    vals = tab.settings.values()
    assert {"agg", "n_sectors", "z_agg", "cmap", "show_colorbar"} <= set(vals)
    # Value + direction auto-seeded -> a polar axes + colorbar, no error fallback.
    assert tab._xyz == ["co2_flux", "wind_dir"]
    assert any(ax.name == "polar" for ax in tab.canvas.fig.axes)
    assert not _fallback(tab)

    # Per-sector results table is populated (8 sectors x value columns).
    assert tab.wr_table.rowCount() == 8
    headers = [tab.wr_table.horizontalHeaderItem(c).text()
               for c in range(tab.wr_table.columnCount())]
    assert headers[0] == "Sector" and "MEAN" in headers and "N_VALS" in headers
    assert tab.wr_table.item(0, 0).text() == "N"  # first sector is North

    # Copy-to-clipboard writes the table as tab-separated text.
    assert tab.wr_copy_btn.isEnabled()
    tab._copy_windrose_table()
    clip = QApplication.clipboard().text()
    assert clip.splitlines()[0].startswith("Sector\t")
    assert len(clip.splitlines()) == 9  # header + 8 sectors

    # Roles are assigned via the dropdowns (drag onto a field or pick), not by
    # clicking the list -- a list click does not change the roles.
    tab._on_selected("air_temperature", False)
    assert tab._xyz == ["co2_flux", "wind_dir"]
    # Add the optional colour variable via its dropdown (marks dirty, no live
    # re-render) and change the aggregation.
    assert tab.update_btn.isEnabled() is False
    tab.settings.wr_zcol.setCurrentText("air_temperature")
    assert tab.update_btn.isEnabled() is True
    assert tab._xyz == ["co2_flux", "wind_dir", "air_temperature"]
    tab.settings.wr_agg.setCurrentText("median")
    tab.settings.wr_nsectors.setValue(16)
    tab.update_btn.click()
    QApplication.processEvents()
    assert not _fallback(tab)
    # Optional colour variable adds a Z column to the results table.
    headers = [tab.wr_table.horizontalHeaderItem(c).text()
               for c in range(tab.wr_table.columnCount())]
    assert "Z" in headers

    # Hiding the colorbar drops the extra axes (only the polar axes remains).
    tab.settings.wr_show_colorbar.setChecked(False)
    tab.update_btn.click()
    QApplication.processEvents()
    assert len(tab.canvas.fig.axes) == 1
    assert not _fallback(tab)

    # Copy Python lives in the title bar and emits a runnable WindRosePlot snippet.
    from diive.gui.widgets.copy_button import CopyPythonButton
    assert isinstance(tab.copy_btn, CopyPythonButton)
    code = tab._python_code()
    assert "dv.plotting.WindRosePlot(" in code and "co2_flux" in code


def test_all_plot_tabs_have_copy_python(app):
    """Every plot tab carries a Copy Python button whose codegen yields a
    runnable snippet for the right diive plot class (the GUI separation rule:
    the snippet is built by the library, the button only copies it)."""
    import numpy as np
    import pandas as pd
    from diive.gui.tabs.plotting import PlottingTab
    from diive.gui.widgets.copy_button import CopyPythonButton
    from diive.gui.widgets import plot_settings as ps

    idx = pd.date_range("2021-01-01", periods=4000, freq="30min",
                        name="TIMESTAMP_MIDDLE")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "NEE_CUT_REF_f": rng.normal(-2, 5, len(idx)),
        "Tair_f": rng.normal(10, 6, len(idx)),
        "VPD_f": rng.uniform(0, 25, len(idx)),
        "wind_dir": rng.uniform(0, 360, len(idx)),
    }, index=idx)

    # plot type -> the dv.plotting class its snippet must call.
    cases = {
        ps.HEATMAP: "HeatmapDateTime",
        ps.HEATMAP_YEARMONTH: "HeatmapYearMonth",
        ps.HEATMAP_XYZ: "HeatmapXYZ",
        ps.TIMESERIES: "TimeSeries",
        ps.DIELCYCLE: "DielCycle",
        ps.CUMULATIVE_YEAR: "CumulativeYear",
        ps.CUMULATIVE: "Cumulative",
        ps.HISTOGRAM: "HistogramPlot",
        ps.RIDGELINE: "RidgeLinePlot",
        ps.SHIFTEDDIST: "ShiftedDistributionPlot",
        ps.HEXBIN: "HexbinPlot",
        ps.SCATTER: "ScatterXY",
        ps.WINDROSE: "WindRosePlot",
        ps.TREERING: "TreeRingPlot",
        ps.WATERFALL: "WaterfallPlot",
    }
    for plot_type, classname in cases.items():
        tab = PlottingTab(plot_type, plot_type)
        tab.widget()
        tab.on_data_loaded(df, set())
        QApplication.processEvents()
        assert isinstance(tab.copy_btn, CopyPythonButton), plot_type
        code = tab._python_code()
        assert code is not None, plot_type
        # Most snippets call the class directly; HeatmapXYZ goes through the
        # `from_gridaggregator` classmethod, so accept both forms.
        assert (f"dv.plotting.{classname}(" in code
                or f"dv.plotting.{classname}." in code), plot_type
        assert ".plot(" in code and code.rstrip().endswith("plt.show()"), plot_type
        # The snippet runs against a frame named `df` without raising.
        ns = {"df": df}
        exec(code.replace("plt.show()", 'plt.close("all")'), ns)


def test_compound_extremes_tab(app):
    # Analyze ▸ Compound extremes: two role-based variable combos (VPD / SWC) auto
    # seeded, run classifies + renders the quadrant scatter, Copy Python emits a
    # runnable snippet. The bundled CH-DAV example carries VPD_f + SWC_FF0_0.15_1.
    from diive.configs.exampledata import load_exampledata_parquet
    from diive.gui.tabs.compound_extremes import CompoundExtremesTab

    df = load_exampledata_parquet()
    tab = CompoundExtremesTab()
    tab.widget()
    tab.on_data_loaded(df, set())
    QApplication.processEvents()

    # Variable combos auto-seed VPD / SWC and show the availability tick.
    assert tab.var1_combo.currentText() == "VPD_f"
    assert tab.var2_combo.currentText() == "SWC_FF0_0.15_1"
    assert tab._avail1.text() == "✓" and tab._avail2.text() == "✓"
    # Default directions: var1 high (VPD), var2 low (SWC).
    assert tab.dir1_combo.currentText() == "high"
    assert tab.dir2_combo.currentText() == "low"

    # Run classifies + plots. Default = monthly, deseasonalized, threshold 2.
    tab.run_btn.click()
    QApplication.processEvents()
    assert tab._ce is not None
    assert len(tab._ce.results) == 120  # 10 years x 12 months
    assert int(tab._ce.counts["Air"]) == 3
    assert "monthly periods" in tab.status.text()
    # One axes with the scatter drawn (>=1 collection).
    assert len(tab.canvas.fig.axes) == 1
    assert tab.canvas.fig.axes[0].collections

    # Switching to whole-record standardization changes the flagged set.
    tab.std_combo.setCurrentText("Whole-record")
    tab.run_btn.click()
    QApplication.processEvents()
    assert int(tab._ce.counts["Soil"]) == 4

    # Copy Python yields a runnable CompoundExtremes snippet.
    code = tab._python_code()
    assert "dv.analysis.CompoundExtremes(" in code
    assert "CompoundExtremesPlot" in code
    assert "'VPD_f'" in code and "'SWC_FF0_0.15_1'" in code

    # Same-variable selection is rejected with a message, not a crash.
    tab.var2_combo.setCurrentText("VPD_f")
    tab.run_btn.click()
    QApplication.processEvents()
    assert "must differ" in tab.status.text()


def test_footprint_tab(app):
    """The footprint tab draws the model of the typed-in values without data."""
    from diive.flux.lowres.footprint import ffp_footprint
    from diive.gui.registry import MENU_TAB_CLASSES

    tab = MENU_TAB_CLASSES["Flux footprint"]()
    w = tab.widget()
    w.resize(1400, 900)  # the map needs room, as in the main window
    w.show()
    _wait_for_worker(tab)  # the tab draws the default values on build

    # Map, profile and cumulative; the peak matches the library call.
    titles = [ax.get_title(loc="left") for ax in tab.canvas.fig.axes]
    assert "Flux footprint" in titles
    assert tab._plot.ax_profile is not None and tab._plot.ax_cumulative is not None
    ref = ffp_footprint(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.1,
                        wind_dir=230., verbose=0)
    assert tab._plot.peak_distance == ref.x_ci_max
    assert tab.status.text().startswith(f"Peak at {ref.x_ci_max:.0f} m")

    # A value outside the model's range gives a message, no plot.
    tab.ol.setValue(-1)
    tab._debounce.flush()
    _wait_for_worker(tab)
    assert tab._plot is None
    assert "zm / ol must be larger than -15.5" in tab.status.text()

    # Mean wind speed instead of z0, no profile panel, along-wind frame.
    tab.ol.setValue(30)
    tab.rough_combo.setCurrentText("Mean wind speed")
    tab.show_profile.setChecked(False)
    tab.use_wd.setChecked(False)
    tab._debounce.flush()
    _wait_for_worker(tab)
    assert tab._plot is not None and not tab._plot.is_geographic
    assert tab.canvas.fig.axes == [tab._plot.ax]  # the colour bar is an inset of the map
    assert tab._plot.colorbar.ax in tab._plot.ax.child_axes
    assert tab._plot_params["z0"] is None and tab._plot_params["umean"] == 3.0

    # Copy Python reproduces the run; state round-trips into a new tab.
    code = tab._python_code()
    assert "dv.flux.ffp_footprint(" in code and "umean=3.0" in code
    assert "wind_dir" not in code and "z0" not in code
    state = tab.save_state()
    other = MENU_TAB_CLASSES["Flux footprint"]()
    ow = other.widget()
    ow.resize(1400, 900)
    ow.show()
    other.restore_state(state)
    _wait_for_worker(other)
    assert other._python_code() == code
    assert other._plot.peak_distance == tab._plot.peak_distance

    # Contours that are not numbers: a message instead of a run.
    tab.rs.setText("10, abc")
    tab.rs.editingFinished.emit()
    tab._debounce.flush()
    assert "Contours must be numbers" in tab.status.text()
    assert tab._python_code() is None
    # #452: 100 % is outside the model, not a list in another unit.
    tab.rs.setText("10, 50, 100")
    tab._request()
    assert "at most 90 %" in tab.status.text()

    # #452: an input error cancels a run for earlier values, which used to land and
    # draw over the message.
    tab.rs.setText("10, 50, 80")
    tab._request()
    tab.rs.setText("10, abc")
    tab._request()
    _wait_for_worker(tab)
    assert tab._plot is None
    assert "Contours must be numbers" in tab.status.text()

    # #452: display controls and the highlight redraw the last result without a run.
    tab.rs.setText("10, 50, 80")
    tab._request()
    _wait_for_worker(tab)
    result = tab._plot.result
    tab.show_rings.setChecked(False)
    tab.show_profile.setChecked(True)
    tab.source_area.setValue(50)
    assert not tab._runner.is_busy and not tab._debounce.pending()
    assert tab._plot.result is result
    assert tab._plot.source_area_r == 0.5
    assert tab._plot.ax_profile is not None  # redrawn with the profile panel
    w.close()
    ow.close()


def test_footprint_tab_arrangement_follows_canvas_shape(app):
    """L455: a narrow canvas shows the map above the profile panels, a wide one beside
    them, and a resize switches. The map has no subtitle (the status line has it)."""
    from diive.gui.registry import MENU_TAB_CLASSES

    tab = MENU_TAB_CLASSES["Flux footprint"]()
    w = tab.widget()
    w.resize(1000, 900)  # the narrowest main window
    w.show()
    _wait_for_worker(tab)
    _pump()
    p = tab._plot
    assert tab._map_on_top
    assert p.ax.bbox.y0 > p.ax_profile.bbox.y1 and p.ax.bbox.y0 > p.ax_cumulative.bbox.y1
    assert p.ax.bbox.width > 300  # was about 50 px before
    assert p.info_text() not in [t.get_text() for t in p.ax.texts]

    w.resize(1700, 900)
    _pump()
    tab._arrange_timer.timeout.emit()  # as when the size has settled
    p = tab._plot
    assert not tab._map_on_top
    assert p.ax.bbox.x1 < p.ax_profile.bbox.x0
    w.close()


def test_footprint_tab_estimates_h(app):
    """#454: stable records get h from Eq. B1, unstable ones keep the entered h with a note."""
    from diive.flux.lowres.boundarylayer import blh_stable, coriolis_parameter
    from diive.gui.registry import MENU_TAB_CLASSES

    tab = MENU_TAB_CLASSES["Flux footprint"]()
    w = tab.widget()
    w.resize(1400, 900)
    w.show()
    _wait_for_worker(tab)
    assert not tab.lat.isEnabled() and tab.h_note.isHidden()

    # Stable: the model runs with the B1 height, the h box shows it and is locked.
    tab.ol.setValue(80)
    tab.estimate_h.setChecked(True)
    tab.lat.setValue(46.5)
    tab._debounce.flush()
    _wait_for_worker(tab)
    expected = float(blh_stable(0.4, 80., coriolis_parameter(46.5)))
    assert tab._plot_params["h"] == expected
    assert not tab.h.isEnabled() and round(tab.h.value()) == round(expected)
    assert "Nieuwstadt" in tab.h_note.text() and not tab.h_note.isHidden()
    assert f"h={expected}" in tab._python_code()

    # Unstable: the entered h is used again, with the reason in the note.
    tab.ol.setValue(-50)
    tab.h.setValue(1200)
    tab._debounce.flush()
    _wait_for_worker(tab)
    assert tab.h.isEnabled() and tab._plot_params["h"] == 1200.
    assert "one record cannot give its height" in tab.h_note.text()

    # The estimate and the latitude survive a save and restore.
    state = tab.save_state()
    other = MENU_TAB_CLASSES["Flux footprint"]()
    ow = other.widget()
    ow.resize(1400, 900)
    ow.show()
    other.restore_state(state)
    _wait_for_worker(other)
    assert other.estimate_h.isChecked() and other.lat.isEnabled() and other.lat.value() == 46.5
    w.close()
    ow.close()


def test_footprint_tab_climatology(app, configured_site, slot_exceptions):
    """#447: the climatology of the loaded data, with h estimated from the data."""
    from types import SimpleNamespace

    import numpy as np
    from PySide6.QtCore import QDate

    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    from diive.flux.lowres.boundarylayer import boundary_layer_height
    from diive.flux.lowres.footprint import ffp_climatology
    from diive.gui.registry import MENU_TAB_CLASSES
    from diive.variables.radiation import potrad

    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    tab = MENU_TAB_CLASSES["Flux footprint"]()
    w = tab.widget()
    w.resize(1600, 900)
    w.show()
    _wait_for_worker(tab)
    tab.on_data_loaded(df)

    def wait_clim():
        _wait_for_worker(SimpleNamespace(_runner=tab._clim_runner))

    # Climatology mode: the variable list and the data controls replace the typed-in values
    tab.mode_combo.setCurrentText("Climatology from data")
    QApplication.processEvents()
    assert tab._varhost.isVisible() and tab.calc_btn.isVisible()
    assert not tab.ol.isVisible() and not tab.show_profile.isEnabled()
    assert tab.turb_cols.picks() == {"ustar": "USTAR", "ol": "MO_LENGTH", "sigmav": "V_SIGMA",
                                     "wind_dir": "WD", "umean": "WS"}
    assert not tab.sigmav_var.isChecked()

    tab.zm.setValue(1.03)
    tab.rough_combo.setCurrentText("Mean wind speed")
    assert tab.half_width.value() == 103  # 100 x zm
    tab.h_source.setCurrentText("Estimate from data")
    assert {k: v for k, v in tab.h_cols.picks().items() if k != "h"} == {
        "heat_flux": "H", "ta": "TA_EP", "pa": "PA_EP"}
    tab.records.setCurrentText("Daytime")
    tab.date_start.setDate(QDate(2021, 7, 5))
    tab.date_end.setDate(QDate(2021, 7, 20))
    tab.cells.setValue(200)
    tab.calc_btn.click()
    assert "Calculating" in tab.status.text()
    wait_clim()

    # The same climatology as the library steps
    site = dict(lat=47.42, lon=8.49, utc_offset=1)
    sel = df.loc["2021-07-05":"2021-07-20"]
    h = boundary_layer_height(sel["USTAR"], sel["MO_LENGTH"], sel["H"], sel["TA_EP"],
                              pa=sel["PA_EP"], verbose=0, **site)["BLH"]
    keep = potrad(sel.index, **site) > 0
    day, h_day = sel[keep], h[keep]
    ref = ffp_climatology(zm=1.03, h=h_day, ol=day["MO_LENGTH"], sigmav=day["V_SIGMA"],
                          ustar=day["USTAR"], wind_dir=day["WD"], umean=day["WS"],
                          domain=[-103., 103., -103., 103.], nx=200, verbose=0)
    clim = tab.climatology
    assert clim.n == ref.n and 0 < ref.n < len(day)
    np.testing.assert_array_equal(clim.fclim_2d, ref.fclim_2d)
    assert tab._clim["n_in"] == len(day)
    assert tab._plot.is_climatology and len(tab._plot.contours) == 8
    assert tab._hero_metrics[0][1] == f"{ref.n:,}"
    assert tab._hero_metrics[1][1] == f"{len(day) - ref.n:,}"
    assert tab.status.text().startswith(f"{ref.n:,} of {len(day):,} records")
    assert tab._plot.colorbar is not None and tab._plot.ax_profile is None

    # Display toggles and the highlight redraw the last result without a run
    tab.show_rings.setChecked(False)
    tab.source_area.setValue(50)
    assert not tab._clim_runner.is_busy and tab.climatology is clim
    assert tab._plot.source_area_r == 0.5

    # Add the estimated h to the dataset
    added = []
    tab.featuresCreated.connect(added.append)
    assert tab.add_h_btn.isEnabled()
    tab.add_h_btn.click()
    assert list(added[0].columns) == ["BLH"]
    pd.testing.assert_series_equal(added[0]["BLH"], h, check_names=False)
    # The data push that follows keeps the result and the picks, also a "(none)", and
    # offers the new column for h
    tab.h_cols.combos()["pa"].setCurrentText("(none)")
    tab.on_data_loaded(df.assign(BLH=h))
    assert tab.h_cols.picks()["pa"] == "(none)" and tab.h_cols.picks()["h"] == "BLH"
    assert tab.climatology is clim and tab.turb_cols.picks()["ol"] == "MO_LENGTH"
    tab.h_cols.combos()["pa"].setCurrentText("PA_EP")

    # Copy Python reproduces the climatology
    code = tab._python_code()
    # L488: the snippet calls the library function the tab runs
    assert "dv.flux.ffp_climatology_from_data(" in code and "blh=dict(" in code
    assert "records='daytime'" in code
    ns = {"df": df}
    exec(compile(code.replace("plt.show()", "plt.close('all')"), "<clim>", "exec"), ns)
    np.testing.assert_array_equal(ns["clim"].fclim_2d, clim.fclim_2d)

    # A second Calculate during a run replaces the first: only the newest result lands
    tab.records.setCurrentText("Stable (L > 0)")
    tab.calc_btn.click()
    tab.records.setCurrentText("Unstable (L < 0)")
    tab.h_source.setCurrentText("Constant")
    tab.calc_btn.click()
    wait_clim()
    assert tab._clim["req"]["records"] == "unstable" and tab._clim["h"] is None
    unstable = sel[sel["MO_LENGTH"] < 0]
    assert tab._clim["n_in"] == len(unstable)
    assert not tab.add_h_btn.isEnabled()

    # A missing column gives a message, no run
    tab.turb_cols.combos()["ol"].setCurrentText("(none)")
    tab.calc_btn.click()
    assert "Pick a column for the Obukhov length" in tab.status.text()
    assert tab.climatology is None and tab._python_code() is None
    tab.turb_cols.combos()["ol"].setCurrentText("MO_LENGTH")

    # State round-trips into a new tab, which waits for Calculate
    state = tab.save_state()
    other = MENU_TAB_CLASSES["Flux footprint"]()
    ow = other.widget()
    ow.resize(1600, 900)
    ow.show()
    other.on_data_loaded(df)
    other.restore_state(state)
    assert other.mode_combo.currentText() == "Climatology from data"
    assert other._python_code() == tab._python_code()

    # Back to the single mode: the typed-in values run again
    tab.mode_combo.setCurrentText("Single record")
    _wait_for_worker(tab)
    assert tab._plot is not None and not tab._plot.is_climatology
    assert not tab._varhost.isVisible()
    w.close()
    ow.close()
    # The climatology ran on all cores. joblib keeps its worker processes for the next
    # run, and no child process may outlive the module (_worker_process).
    from joblib.externals.loky import get_reusable_executor
    get_reusable_executor().shutdown(wait=True)


def test_footprint_tab_review_fixes(app, configured_site, slot_exceptions):
    """Footprint review 2026-12: L470, L471, L479, L480 and L486."""
    from types import SimpleNamespace

    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    from diive.gui.registry import MENU_TAB_CLASSES

    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.loc["2021-07-01":"2021-07-03"]
    tab = MENU_TAB_CLASSES["Flux footprint"]()
    w = tab.widget()
    w.resize(1600, 900)
    w.show()
    _wait_for_worker(tab)

    def wait_clim():
        _wait_for_worker(SimpleNamespace(_runner=tab._clim_runner))

    # L486 (b): the latitude of the estimate comes from Project settings
    assert tab.lat.value() == 47.42
    # L486 (a): the entered h comes back when the estimate ends, and the project
    # keeps it, not the estimate
    tab.h.setValue(800)
    tab.ol.setValue(80)
    tab.estimate_h.setChecked(True)
    tab._debounce.flush()
    _wait_for_worker(tab)
    assert round(tab.h.value()) != 800 and tab.save_state()["controls"]["h"] == 800
    tab.estimate_h.setChecked(False)
    tab._debounce.flush()
    _wait_for_worker(tab)
    assert tab.h.value() == 800 and tab._plot_params["h"] == 800

    tab.on_data_loaded(df)
    tab.mode_combo.setCurrentText("Climatology from data")
    QApplication.processEvents()
    tab.zm.setValue(1.5)
    tab.rough_combo.setCurrentText("Mean wind speed")
    tab.n_jobs.setValue(1)
    tab.cells.setValue(100)
    tab.h_source.setCurrentText("Estimate from data")
    tab.calc_btn.click()
    wait_clim()
    assert "Settings changed" not in tab.status.text() and tab.add_h_btn.isEnabled()

    # L479: a change made during the run is flagged when the result lands
    tab.calc_btn.click()
    tab.records.setCurrentText("Stable (L > 0)")
    wait_clim()
    assert tab._clim["req"]["records"] == "all"
    assert "Settings changed" in tab.status.text()
    tab.records.setCurrentText("All records")

    # L480: back in climatology mode, the map renders once, at its final size. It
    # rendered at the width of the single mode first and then twice more.
    tab.mode_combo.setCurrentText("Single record")
    _wait_for_worker(tab)
    _pump()
    sizes = []
    tab.canvas.mpl_connect("draw_event", lambda _e: sizes.append(tuple(tab.canvas.fig.bbox.size)))
    tab.mode_combo.setCurrentText("Climatology from data")
    assert sizes == []
    for _ in range(5):
        _pump()
        time.sleep(0.05)
    assert sizes == [tuple(tab.canvas.fig.bbox.size)]
    assert tab._plot.is_climatology

    # L470: in single mode the climatology is not the current plot, so a display
    # toggle before the single result lands draws nothing. A climatology that failed
    # meanwhile does not break a redraw.
    tab.mode_combo.setCurrentText("Single record")
    assert tab._plot is None
    tab.show_rings.setChecked(False)
    _wait_for_worker(tab)
    assert not tab._plot.is_climatology
    clim_plot = tab._clim["plot"]
    tab._on_clim_failed("failed")
    tab._plot = clim_plot
    tab._redraw()  # raised TypeError in _render_climatology
    tab.mode_combo.setCurrentText("Climatology from data")
    QApplication.processEvents()
    tab.calc_btn.click()
    wait_clim()

    # L471: a new column keeps the estimated h, other records drop it
    tab.on_data_loaded(df.assign(X=1.))
    assert tab.add_h_btn.isEnabled()
    tab.on_data_loaded(df.loc["2021-07-02":])
    assert not tab.add_h_btn.isEnabled() and tab._clim["h"] is None
    assert "data changed" in tab.status.text()

    # L486 (c): a saved column that is not in the data is reported
    state = tab.save_state()
    state["clim"]["col_ol"] = "NOT_THERE"
    other = MENU_TAB_CLASSES["Flux footprint"]()
    ow = other.widget()
    other.on_data_loaded(df)
    other.restore_state(state)
    assert "no longer available" in other.status.text()
    assert "Obukhov length L" in other.status.text()

    # L486 (d): without timestamps the date edits are off and the run uses all records
    tab.h_source.setCurrentText("Constant")
    tab.on_data_loaded(df.reset_index(drop=True))
    assert not tab.date_start.isEnabled() and not tab.date_end.isEnabled()
    code = tab._python_code()
    assert "start=" not in code and "end=" not in code
    w.close()
    ow.close()


def test_footprint_tab_lowercase_h_column(app):
    """A boundary-layer height column named h is picked as h, not as the heat flux H."""
    from diive.gui.registry import MENU_TAB_CLASSES

    df = pd.DataFrame({"h": [1000., 1100.], "USTAR": [0.3, 0.4]},
                      index=pd.date_range("2021-07-01 00:15", periods=2, freq="30min"))
    tab = MENU_TAB_CLASSES["Flux footprint"]()
    w = tab.widget()
    tab.on_data_loaded(df)
    picks = tab.h_cols.picks()
    assert picks["h"] == "h" and picks["heat_flux"] != "h"
    w.close()


def test_select_records_tab(app):
    # Data ▸ Select records by condition: pick a target (left list), build
    # keep/remove operations from a condition variable + range, stack several,
    # then emit the {target}_SEL column.
    import diive as dv
    from diive.core.metadata import ATTRS_KEY
    from diive.gui.tabs.select_records import SelectRecordsTab

    df = dv.load_exampledata_parquet()
    tab = SelectRecordsTab()
    tab.widget()
    tab.on_data_loaded(df, set())
    QApplication.processEvents()

    out_name = "NEE_CUT_REF_f_SEL"
    tab._select("NEE_CUT_REF_f")
    QApplication.processEvents()
    # Undo/Reset disabled, Add disabled until an operation is applied.
    assert not tab.undo_btn.isEnabled() and not tab.add_btn.isEnabled()

    # Step 1 — KEEP where Tair_f in [15, 20].
    tab.cond_combo.setCurrentText("Tair_f")
    QApplication.processEvents()
    assert tab.cond_mark.text() == "✓"
    tab.lower.setValue(15.0)
    tab.upper.setValue(20.0)
    tab.mode.setCurrentIndex(0)  # keep
    tab._apply_op()
    QApplication.processEvents()
    keep1 = df["Tair_f"].between(15.0, 20.0)
    target_valid = df["NEE_CUT_REF_f"].notna()
    assert int((tab._keep_mask & target_valid).sum()) == int((keep1 & target_valid).sum())
    assert tab.add_btn.isEnabled() and tab.undo_btn.isEnabled()
    assert len(tab._steps) == 1

    # Step 2 — REMOVE where VPD_f in [10, 100] (operations stack).
    tab.cond_combo.setCurrentText("VPD_f")
    QApplication.processEvents()
    tab.lower.setValue(10.0)
    tab.upper.setValue(100.0)
    tab.mode.setCurrentIndex(1)  # remove
    tab._apply_op()
    QApplication.processEvents()
    remove2 = df["VPD_f"].between(10.0, 100.0)
    expected_mask = keep1 & ~remove2
    assert int((tab._keep_mask & target_valid).sum()) == int((expected_mask & target_valid).sum())
    assert len(tab._steps) == 2

    # Add emits the accumulated working series with provenance (all steps).
    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab._add()
    QApplication.processEvents()
    assert out_name in emitted["df"].columns
    assert emitted["df"].attrs[ATTRS_KEY][out_name]["params"]["steps"] == tab._steps
    sel = emitted["df"][out_name]
    assert len(sel) == len(df)  # full index kept (out-of-range -> NaN)
    assert int(sel.notna().sum()) == int((expected_mask & target_valid).sum())

    # Copy Python: one keep_records_where line per step, with invert for remove.
    code = tab._python_code()
    compile(code, "<gen>", "exec")
    assert code.count("dv.keep_records_where(") == 2
    assert "condition_var='Tair_f'" in code and "condition_var='VPD_f'" in code
    assert "invert=True" in code  # the remove step

    # Undo drops the last step and rebuilds the mask.
    tab._undo()
    QApplication.processEvents()
    assert len(tab._steps) == 1
    assert int((tab._keep_mask & target_valid).sum()) == int((keep1 & target_valid).sum())

    # Reset clears everything back to the full target.
    tab._reset_steps()
    QApplication.processEvents()
    assert tab._steps == [] and not tab.add_btn.isEnabled()
    assert bool(tab._keep_mask.all())

    # The condition may be the target itself (filter a variable by its own value).
    tab.cond_combo.setCurrentText("NEE_CUT_REF_f")
    assert tab._validate() is None


def test_params_apply_only_on_update_button(window):
    # Editing a parameter must NOT re-render; only the "Update plot" button
    # applies pending changes. (Variable selection still renders live — covered
    # elsewhere.) Use a spinbox, which DOES emit `changed`, to prove the tab no
    # longer renders on that signal.
    import numpy as np
    window._open_menu_tab("Time series")
    tab = window._menu_tab_list[-1]
    QApplication.processEvents()

    def _main_line(tab):
        return max((l for l in tab.canvas.fig.axes[0].get_lines()),
                   key=lambda l: np.asarray(l.get_xdata()).size)

    before = _main_line(tab).get_linewidth()
    tab.settings.linewidth.setValue(before + 4.0)  # emits `changed`
    QApplication.processEvents()
    assert _main_line(tab).get_linewidth() == before  # not applied yet
    tab.update_btn.click()
    QApplication.processEvents()
    assert _main_line(tab).get_linewidth() != before  # button applied it


def test_keep_daterange_library():
    df = dv.load_exampledata_parquet()
    sub = dv.times.keep_daterange(df, "2021-06-01", "2021-06-30 23:30")
    assert sub.index.min() >= pd.Timestamp("2021-06-01")
    assert sub.index.max() <= pd.Timestamp("2021-06-30 23:30")
    assert len(sub) < len(df)
    assert df.shape[0] == 175296  # original untouched (non-destructive)
    # Open bounds and invalid order.
    assert dv.times.keep_daterange(df, start="2022-01-01").index.min() >= pd.Timestamp("2022-01-01")
    with pytest.raises(ValueError):
        dv.times.keep_daterange(df, "2022-01-01", "2021-01-01")


def test_gui_daterange_subselection(window):
    full_shape = window._full_data.shape
    assert window._data is window._full_data  # full range initially
    assert not window._reset_range_act.isEnabled()
    # Narrow to one month (non-destructive: full record kept in the background).
    window._range = (pd.Timestamp("2021-06-01"), pd.Timestamp("2021-06-30 23:30"))
    window._apply_range()
    QApplication.processEvents()
    assert window._data.shape[0] < full_shape[0]
    assert window._full_data.shape == full_shape  # original intact
    assert window._reset_range_act.isEnabled()
    # Tabs see the narrowed data.
    assert window._tabs[0].varpanel.list.count() == window._data.shape[1]
    # Reset restores the full range.
    window._reset_range()
    QApplication.processEvents()
    assert window._data.shape == full_shape
    assert not window._reset_range_act.isEnabled()


def test_add_dataset_extends_without_overwrite(window):
    # "Add to current data" must EXTEND the record, not replace it: union the
    # timestamps (append new periods), keep existing values on overlap (never
    # overwrite), fill only new rows/gaps from the incoming file. Existing
    # variables are extended (documented in metadata, NOT flagged NEW); only
    # genuinely new columns get the NEW flag.
    from diive.gui import metadata_store

    step = pd.Timedelta("30min")
    base_idx = pd.date_range("2021-01-01", periods=6, freq="30min",
                             name="TIMESTAMP_END")
    base = pd.DataFrame({"TA": [1., 2., 3., 4., 5., 6.],
                         "RH": [10., 20., 30., 40., 50., 60.]}, index=base_idx)
    window._set_data(base, source="base.parquet")
    QApplication.processEvents()

    # Incoming file: overlaps the last two timestamps (different values, must be
    # ignored), adds three new timestamps for TA, and brings one brand-new column.
    overlap = base_idx[-2:]
    new_ts = pd.date_range(base_idx[-1] + step, periods=3, freq="30min")
    new_idx = overlap.append(new_ts)
    new_df = pd.DataFrame({"TA": [999.] * 5, "NEWVAR": [7., 8., 9., 10., 11.]},
                          index=new_idx)
    new_df.index.name = "TIMESTAMP_END"

    window._add_dataset(new_df, "more.parquet")
    QApplication.processEvents()
    fd = window._full_data

    # New timestamps appended; existing values on the overlap are preserved.
    assert len(fd) == 9
    assert list(fd["TA"].loc[overlap]) == [5., 6.]      # existing wins, not 999
    assert list(fd["TA"].loc[new_ts]) == [999.] * 3     # new rows filled from file
    # Brand-new column added, NaN where the old record had no data for it.
    assert "NEWVAR" in fd.columns
    assert pd.isna(fd["NEWVAR"].loc[base_idx[0]])
    assert list(fd["NEWVAR"].loc[new_ts]) == [9., 10., 11.]

    # NEW flag: only the genuinely new column, never the extended existing ones.
    assert "NEWVAR" in window._created
    assert "TA" not in window._created and "RH" not in window._created

    # Metadata: the extended column records the extension; an untouched existing
    # column does not; the new column gets an 'Imported from' baseline.
    store = metadata_store.manager.store
    assert any("Extended with data from" in p.operation
               for p in store.peek("TA").provenance)
    assert not any("Extended" in p.operation for p in store.peek("RH").provenance)
    assert any("Imported from" in p.operation
               for p in store.peek("NEWVAR").provenance)


def _record_warnings(monkeypatch):
    """Replace QMessageBox.warning with a recorder (no modal dialog)."""
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda parent, title, text, *a, **k: shown.append(text))
    return shown


@pytest.mark.parametrize("new_freq, start", [
    ("10min", "2021-01-01 03:10"),   # another resolution
    ("30min", "2021-01-01 03:15"),   # same resolution, other time steps
])
def test_add_dataset_refuses_other_time_resolution(window, monkeypatch,
                                                   new_freq, start):
    # L331: one dataset has one time resolution. 10-min data added to 30-min
    # data (or 30-min data at :15/:45) used to be merged, and later the steps
    # that regularize (Stepwise screening, Feature engineering, heatmaps)
    # silently dropped those records. Now the add is refused and nothing changes.
    base_idx = pd.date_range("2021-01-01", periods=6, freq="30min",
                             name="TIMESTAMP_END")
    base = pd.DataFrame({"TA": [1., 2., 3., 4., 5., 6.]}, index=base_idx)
    window._set_data(base, source="base.parquet")
    QApplication.processEvents()
    before = window._full_data

    new_idx = pd.date_range(start, periods=12, freq=new_freq, name="TIMESTAMP_END")
    new_df = pd.DataFrame({"TA": 9., "NEWVAR": 7.}, index=new_idx)
    shown = _record_warnings(monkeypatch)
    window._add_dataset(new_df, "other.parquet")
    QApplication.processEvents()

    assert window._full_data is before            # same frame, nothing merged
    assert list(window._full_data.columns) == ["TA"]
    assert "NEWVAR" not in window._created
    assert len(shown) == 1
    if new_freq == "10min":
        assert "30min" in shown[0] and "10min" in shown[0]
        assert "same time resolution" in shown[0]
    else:
        assert "time grid" in shown[0]


def test_add_dataset_later_period_gives_a_regular_index(window, monkeypatch):
    # L331/L332: same-resolution data from a later period are added, and the gap
    # between the two periods becomes empty rows, so the index stays regular
    # (a gapped index made the flux chain and MDS fail after a project reopen).
    base_idx = pd.date_range("2021-01-01", periods=6, freq="30min",
                             name="TIMESTAMP_END")
    base = pd.DataFrame({"TA": [1., 2., 3., 4., 5., 6.]}, index=base_idx)
    window._set_data(base, source="base.parquet")
    QApplication.processEvents()

    new_idx = pd.date_range("2021-01-02", periods=4, freq="30min",
                            name="TIMESTAMP_END")
    new_df = pd.DataFrame({"TA": [7., 8., 9., 10.]}, index=new_idx)
    shown = _record_warnings(monkeypatch)
    window._add_dataset(new_df, "later.parquet")
    QApplication.processEvents()

    fd = window._full_data
    assert shown == []
    expected = pd.date_range(base_idx[0], new_idx[-1], freq="30min")
    assert fd.index.equals(expected)
    assert fd.index.name == "TIMESTAMP_END"
    assert pd.infer_freq(fd.index) == "30min"
    assert list(fd["TA"].loc[base_idx]) == [1., 2., 3., 4., 5., 6.]
    assert list(fd["TA"].loc[new_idx]) == [7., 8., 9., 10.]
    gap = fd["TA"].loc[base_idx[-1] + pd.Timedelta("30min"):
                       new_idx[0] - pd.Timedelta("30min")]
    assert len(gap) == 42 and gap.isna().all()     # empty rows in the gap
    assert window._data.index.equals(expected)     # pushed to the tabs


def test_open_project_warns_once_about_mixed_resolutions(window, tmp_path, monkeypatch):
    # L331: projects saved by earlier versions can hold records of two time
    # resolutions. Opening one says so in the Log once, and leaves the data as
    # they are.
    from diive.gui import app as app_mod
    idx = pd.date_range("2021-01-01", periods=96, freq="30min").append(
        pd.date_range("2021-01-03 00:10", periods=144, freq="10min"))
    idx.name = "TIMESTAMP_END"
    mixed = pd.DataFrame({"TA": range(len(idx))}, index=idx, dtype=float)
    window._set_data(mixed, source="mixed.parquet")
    QApplication.processEvents()
    folder = tmp_path / "Mixed.diive"
    assert window._write_project(folder, "Mixed")

    warned = []
    monkeypatch.setattr(app_mod, "warn", lambda msg, **k: warned.append(msg))
    assert window._load_project_folder(folder)
    QApplication.processEvents()
    assert len(warned) == 1
    assert "mixes time resolutions" in warned[0]
    assert "30min" in warned[0] and "10min" in warned[0]
    assert window._full_data.index.equals(idx)     # data unchanged

    # A regular project opens without the warning.
    window._set_data(window._full_data.iloc[:96], source="regular.parquet")
    folder2 = tmp_path / "Regular.diive"
    assert window._write_project(folder2, "Regular")
    warned.clear()
    assert window._load_project_folder(folder2)
    assert warned == []


def _answer_question(monkeypatch, button):
    """Replace QMessageBox.question: record the prompt, answer with `button`."""
    from PySide6.QtWidgets import QMessageBox
    asked = []

    def _question(parent, title, text, *a, **k):
        asked.append(text)
        return button
    monkeypatch.setattr(QMessageBox, "question", _question)
    return asked


def test_add_features_asks_before_replacing_a_column(window, monkeypatch):
    # L334: a new variable named like an existing one (a name typed in Combine
    # variables, or a default such as SW_IN_POT) silently replaced the column.
    # Every Add goes through `_add_features`, which now asks first.
    from PySide6.QtWidgets import QMessageBox
    from diive.core.metadata import ATTRS_KEY, DERIVED, provenance_attr
    from diive.gui import metadata_store

    original = window._full_data["Tair_f"].copy()
    new = pd.DataFrame({"Tair_f": original * 0 + 99., "BRANDNEW": 1.},
                       index=original.index)
    new.attrs[ATTRS_KEY] = {c: provenance_attr(origin=DERIVED, operation="test")
                            for c in new.columns}

    # Cancel: nothing changes, not even the column without a clash.
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.Cancel)
    before = window._full_data
    window._add_features(new)
    QApplication.processEvents()
    assert len(asked) == 1 and "Tair_f" in asked[0] and "BRANDNEW" not in asked[0]
    assert window._full_data is before
    pd.testing.assert_series_equal(window._full_data["Tair_f"], original)
    assert "BRANDNEW" not in window._full_data.columns
    assert "Tair_f" not in window._created
    assert metadata_store.manager.store.peek("Tair_f").origin != DERIVED

    # Yes: replaced, and the new column is added too.
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.Yes)
    window._add_features(new)
    QApplication.processEvents()
    assert len(asked) == 1
    assert (window._full_data["Tair_f"].dropna() == 99.).all()
    assert "BRANDNEW" in window._full_data.columns
    assert "Tair_f" in window._data.columns and (window._data["Tair_f"] == 99.).all()

    # No clash, no question.
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.Cancel)
    window._add_features(new[["BRANDNEW"]].rename(columns={"BRANDNEW": "OTHER"}))
    assert asked == [] and "OTHER" in window._full_data.columns


def test_combine_and_potrad_tabs_ask_before_replacing(window, monkeypatch,
                                                       configured_site):
    # The two tabs named in L334, through their real Add buttons: a typed name
    # equal to a measured column, and the default name SW_IN_POT of Potential
    # radiation when the data already have SW_IN_POT.
    from PySide6.QtWidgets import QMessageBox

    window._open_menu_tab("Combine variables")
    tab = window._menu_tab_list[-1]
    tab._assign(1, "Tair_f")
    tab._assign(2, "VPD_f")
    QApplication.processEvents()
    tab.name_edit.setText("NEE_CUT_REF_f")          # the measured column
    original = window._full_data["NEE_CUT_REF_f"].copy()
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.Cancel)
    tab._add()
    QApplication.processEvents()
    assert len(asked) == 1 and "NEE_CUT_REF_f" in asked[0]
    pd.testing.assert_series_equal(window._full_data["NEE_CUT_REF_f"], original)
    # After Cancel the tab says so and Add stays enabled.
    assert tab.status.text().startswith("Nothing added") and tab.add_btn.isEnabled()
    # A new name is added without a question.
    tab.name_edit.setText("TA_X_VPD")
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.Cancel)
    tab._add()
    QApplication.processEvents()
    assert asked == [] and "TA_X_VPD" in window._full_data.columns

    window._add_features(window._full_data[["Rg_f"]].rename(
        columns={"Rg_f": "SW_IN_POT"}))            # data already have SW_IN_POT
    stored = window._full_data["SW_IN_POT"].copy()
    window._open_menu_tab("Potential radiation")
    tab = window._menu_tab_list[-1]
    tab._calculate()
    QApplication.processEvents()
    assert tab._out_name() == "SW_IN_POT" and tab.add_btn.isEnabled()
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.Cancel)
    tab._add()
    QApplication.processEvents()
    assert len(asked) == 1 and "SW_IN_POT" in asked[0]
    pd.testing.assert_series_equal(window._full_data["SW_IN_POT"], stored)
    assert tab.status.text().startswith("Nothing added") and tab.add_btn.isEnabled()
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.Yes)
    tab.name_edit.setText("SW_IN_POT")             # re-enables Add
    tab._add()
    QApplication.processEvents()
    assert len(asked) == 1
    assert not window._full_data["SW_IN_POT"].equals(stored)


def test_events_with_the_same_name_are_all_marked(window):
    # L335: events with one name share one EVENT_* column. Only the last one
    # was marked (two "Harvest" events, May and August: 0 records in May).
    from diive.events import Event
    from diive.gui import events

    events.manager.add(Event(name="Harvest", start="2021-05-01", end="2021-05-02"))
    events.manager.add(Event(name="Harvest", start="2021-08-01", end="2021-08-02"))
    QApplication.processEvents()
    col = window._full_data["EVENT_Harvest"]
    may = col.loc[pd.Timestamp("2021-05-01"):pd.Timestamp("2021-05-02")]
    aug = col.loc[pd.Timestamp("2021-08-01"):pd.Timestamp("2021-08-02")]
    assert len(may) > 0 and (may == 1).all()
    assert len(aug) > 0 and (aug == 1).all()
    assert int(col.sum()) == len(may) + len(aug)
    assert set(col.unique()) == {0, 1}

    # Deleting one of them unmarks only its records.
    assert events.manager.events[0].start.month == 5
    events.manager.remove(0)
    QApplication.processEvents()
    col = window._full_data["EVENT_Harvest"]
    assert (col.loc[may.index] == 0).all()
    assert (col.loc[aug.index] == 1).all()
    assert int(col.sum()) == len(aug)


def test_daterange_dialog_clamps_and_orders(app):
    from diive.gui.widgets.daterange_dialog import DateRangeDialog
    start, end = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31 23:30")
    dlg = DateRangeDialog(start, end)
    # Picks default to the full span and stay within bounds.
    got_start, got_end = dlg.selected_range()
    assert got_start >= start and got_end <= end


def test_window_geometry_clamped_to_screen(app, monkeypatch, example_year):
    # A restored geometry larger than / off the screen (e.g. saved on a bigger
    # monitor) must be pulled back fully on-screen, else the bottom of a full-
    # height tab (the Log) and its scrollbar end up unreachable.
    from PySide6.QtWidgets import QApplication
    import diive
    monkeypatch.setattr(diive, "load_exampledata_parquet", lambda: example_year.copy())
    from diive.gui.app import MainWindow
    win = MainWindow()  # not shown: offscreen applies resize reliably pre-show
    try:
        avail = QApplication.primaryScreen().availableGeometry()
        win.move(avail.x() + 150, avail.y() + 150)
        win.resize(avail.width() + 500, avail.height() + 400)
        win._clamp_to_screen()
        fg = win.frameGeometry()
        assert fg.width() <= avail.width() and fg.height() <= avail.height()
        assert fg.right() <= avail.right() and fg.bottom() <= avail.bottom()
        assert fg.x() >= avail.x() and fg.y() >= avail.y()
    finally:
        _destroy_window(win)


def test_window_fills_workarea_without_clipping(app, monkeypatch, example_year):
    # The startup show must fit the window inside the screen's work area. The
    # Overview's height-for-width stats band reports a very tall *minimum*; if
    # that floor exceeds the work area the window is forced taller than the
    # screen and the bottom of every tab (e.g. a plot's x-axis label and the
    # canvas toolbar) is clipped off-screen.
    from PySide6.QtWidgets import QApplication
    import diive
    monkeypatch.setattr(diive, "load_exampledata_parquet", lambda: example_year.copy())
    from diive.gui.app import MainWindow
    win = MainWindow()
    try:
        win.show_filling_workarea()
        app.processEvents()
        avail = win.screen().availableGeometry()
        g = win.geometry()
        assert g.height() <= avail.height()  # fits vertically (was clipped before)
        assert g.width() <= avail.width()
        assert g.bottom() <= avail.bottom()
    finally:
        _destroy_window(win)


def test_overview_layout_stable_on_zoom(window):
    # The canvas freezes constrained layout after rendering so zoom/pan don't
    # continuously reflow the panels. The heatmap colorbar can trigger a one-time
    # settle over the first couple of zooms (full-range vs zoomed tick-label
    # density), after which the layout must be STABLE — verify repeated zooms no
    # longer move any panel.
    overview = window._tabs[0]
    overview._on_select("NEE_CUT_REF_f")
    QApplication.processEvents()
    fig = overview.canvas.fig
    ts_ax = fig.axes[0]

    def zoom_step(lo, hi):
        x0, x1 = ts_ax.get_xlim()
        ts_ax.set_xlim(x0 + (x1 - x0) * lo, x0 + (x1 - x0) * hi)
        overview.canvas.draw()
        QApplication.processEvents()

    # A couple of settling zooms, then assert the layout no longer shifts.
    zoom_step(0.3, 0.7)
    zoom_step(0.3, 0.7)
    before = [tuple(a.get_position().bounds) for a in fig.axes]
    zoom_step(0.25, 0.75)
    after = [tuple(a.get_position().bounds) for a in fig.axes]
    assert before == after  # stable after the initial settle (no perpetual jitter)

    # A resize must re-solve the frozen layout to the new size (otherwise a layout
    # computed at the tiny pre-show size stays collapsed). After a resize the
    # bottom panels should have a sensible (non-collapsed) width.
    fig.set_size_inches(20, 11)
    overview.canvas._solve_layout()
    QApplication.processEvents()
    bottom_widths = [a.get_position().width for a in fig.axes
                     if a.get_position().y0 < 0.45]
    assert sum(w > 0.1 for w in bottom_widths) >= 3


def test_hover_value_lookup(app, example_year):
    import types
    import numpy as np
    from diive.gui.widgets.hover import HoverAnnotator
    from diive.gui.widgets.mpl_canvas import MplCanvas

    series = example_year["Tair_f"]  # one year -> cheaper heatmap mesh

    # Line panel: snaps to the nearest sample and reports its value.
    canvas = MplCanvas()
    assert isinstance(canvas.hover, HoverAnnotator)
    # Toolbar coordinate readout is hidden; a "Hover values" toggle controls it.
    assert canvas._toolbar.coordinates is False
    assert canvas._hover_toggle.isChecked() and canvas.hover._enabled
    canvas._hover_toggle.setChecked(False)
    assert canvas.hover._enabled is False
    canvas._hover_toggle.setChecked(True)
    ax = canvas.new_axes(1)[0]
    dv.plotting.TimeSeries(series).plot(ax=ax)
    canvas.draw()
    line = next(l for l in ax.get_lines() if np.asarray(l.get_xdata()).size > 2)
    x = np.asarray(line.get_xdata(orig=False), float)
    y = np.asarray(line.get_ydata(orig=False), float)
    i = 5000
    px, py = ax.transData.transform((x[i], y[i]))
    ev = types.SimpleNamespace(inaxes=ax, xdata=x[i], ydata=y[i], x=px, y=py)
    hx, hy, text, marker = canvas.hover._value_at(ax, ev)
    assert marker is True
    assert abs(hy - y[i]) < 1e-9
    assert f"{y[i]:.4g}" in text

    # Heatmap panel: reads the cell under the cursor.
    canvas2 = MplCanvas()
    ax2 = canvas2.new_axes(1)[0]
    dv.plotting.HeatmapDateTime(series).plot(
        ax=ax2, fig=canvas2.fig, cb_digits_after_comma="auto")
    canvas2.draw()
    qm = next(c for c in ax2.collections if c.__class__.__name__ == "QuadMesh")
    xb, yb, vals = canvas2.hover._mesh_grid(qm)
    xc = 0.5 * (xb[10] + xb[11])
    yc = 0.5 * (yb[5] + yb[6])
    ev2 = types.SimpleNamespace(inaxes=ax2, xdata=xc, ydata=yc, x=0, y=0)
    _, _, text2, marker2 = canvas2.hover._heatmap_value(ax2, qm, ev2)
    assert marker2 is False
    assert f"{float(vals[5, 10]):.4g}" in text2

    # The same heatmap drawn as an image reads the same cell and value.
    canvas2i = MplCanvas()
    ax2i = canvas2i.new_axes(1)[0]
    dv.plotting.HeatmapDateTime(series).plot(
        ax=ax2i, fig=canvas2i.fig, cb_digits_after_comma="auto", as_image=True)
    canvas2i.draw()
    text2i = canvas2i.hover._value_at(ax2i, ev2)[2]
    assert text2i == text2

    # A line drawn thinned answers from the full record it carries.
    canvas4 = MplCanvas()
    ax4 = canvas4.new_axes(1)[0]
    dv.plotting.TimeSeries(series).plot(ax=ax4)
    thin = ax4.get_lines()[0]
    thin._diive_hover_xy = (x, y)
    thin.set_data(x[::50], y[::50])  # sample 5001 is no longer drawn
    canvas4.draw()
    px4, py4 = ax4.transData.transform((x[i + 1], y[i + 1]))
    ev4 = types.SimpleNamespace(inaxes=ax4, xdata=x[i + 1], ydata=y[i + 1], x=px4, y=py4)
    hx4, hy4, _, _ = canvas4.hover._value_at(ax4, ev4)
    assert (hx4, hy4) == (x[i + 1], y[i + 1])

    # Scatter panel: snaps to the nearest point and reports x, y (+ z when the
    # points are colour-coded).
    canvas3 = MplCanvas()
    ax3 = canvas3.new_axes(1)[0]
    x3 = example_year["Tair_f"]
    y3 = example_year["NEE_CUT_REF_f"]
    dv.plotting.ScatterXY(x=x3, y=y3, z=x3.copy()).plot(ax=ax3, show_colorbar=True)
    canvas3.draw()
    from matplotlib.collections import PathCollection
    coll = next(c for c in ax3.collections if isinstance(c, PathCollection))
    offs = np.asarray(coll.get_offsets(), float)
    j = len(offs) // 2
    pj = ax3.transData.transform(offs[j])
    ev3 = types.SimpleNamespace(inaxes=ax3, xdata=offs[j, 0], ydata=offs[j, 1],
                                x=pj[0], y=pj[1])
    hx3, hy3, text3, marker3 = canvas3.hover._value_at(ax3, ev3)
    assert marker3 is True
    assert "x:" in text3 and "y:" in text3 and "z:" in text3
    # A cursor far from any point reports nothing for the scatter.
    ev_far = types.SimpleNamespace(inaxes=ax3, xdata=offs[j, 0], ydata=offs[j, 1],
                                   x=pj[0] + 500, y=pj[1] + 500)
    assert canvas3.hover._scatter_value(ax3, coll, ev_far) is None


_HOVER_PAINT_PROBE = r"""
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
app = QApplication([])
from diive.gui.widgets.mpl_canvas import MplCanvas

canvas = MplCanvas(show_toolbar=False)
canvas.resize(700, 500)
canvas.show()
ax = canvas.new_axes(1)[0]
ax.set_facecolor("black")
ax.plot(np.arange(2000), np.sin(np.arange(2000) / 30), color="yellow")
canvas.draw()
for _ in range(5):
    app.processEvents()
fc = canvas._canvas

def screen():
    # The window's backing store: what Qt shows, in device pixels.
    img = fc.window().backingStore().paintDevice().convertToFormat(
        fc.window().backingStore().paintDevice().Format.Format_RGBA8888)
    a = np.frombuffer(img.constBits(), np.uint8)
    a = a.reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width()]
    origin = fc.mapTo(fc.window(), fc.rect().topLeft())
    dpr = fc.device_pixel_ratio
    x0, y0 = round(origin.x() * dpr), round(origin.y() * dpr)
    w, h = int(fc.renderer.width), int(fc.renderer.height)
    return a[y0:y0 + h, x0:x0 + w].copy()

before = screen()
rng = np.random.default_rng(1)
bb = ax.bbox
dpr = fc.device_pixel_ratio
outside_changed = 0
for _ in range(40):
    x = rng.uniform(bb.x0 + 20, bb.x1 - 20)
    y = rng.uniform(bb.y0 + 20, bb.y1 - 20)
    pos = QPointF(x / dpr, fc.height() - y / dpr)
    app.sendEvent(fc, QMouseEvent(QEvent.Type.MouseMove, pos, fc.mapToGlobal(pos),
                                  Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                                  Qt.KeyboardModifier.NoModifier))
    app.processEvents()
    # Outside the drawn tooltip and marker nothing may change.
    box = canvas.hover._drawn
    changed = np.any(screen() != before, axis=2)
    if box is not None:
        h = changed.shape[0]
        changed[max(0, int(h - box.y1) - 1):int(h - box.y0) + 2,
                max(0, int(box.x0) - 1):int(box.x1) + 2] = False
    outside_changed += int(changed.sum())
app.sendEvent(fc, QEvent(QEvent.Type.Leave))
app.processEvents()
assert not canvas.hover._visible
print(dpr, outside_changed, int(np.any(screen() != before, axis=2).sum()))
"""


@pytest.mark.parametrize("scale", ["1", "1.25", "1.5"])
def test_hover_leaves_no_trace_at_fractional_display_scaling(scale):
    # At 125 % or 150 % display scaling the hover's partial repaints left
    # white rows and shifted pixels over the plots (L490). Run in a fresh
    # interpreter: the scale factor is fixed when the QApplication starts.
    import pathlib
    import subprocess

    root = pathlib.Path(__file__).resolve().parent.parent
    env = dict(os.environ, PYTHONPATH=str(root), QT_QPA_PLATFORM="offscreen",
               QT_SCALE_FACTOR=scale)
    out = subprocess.run([sys.executable, "-c", _HOVER_PAINT_PROBE], env=env,
                         cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    dpr, outside_changed, changed_after_leave = out.stdout.split()[-3:]
    assert float(dpr) == float(scale)
    assert int(outside_changed) == 0  # pixels away from the tooltip unchanged
    assert int(changed_after_leave) == 0  # leaving restores every pixel


def test_hover_scatter_picks_the_nearest_point_from_a_per_draw_cache(app, example_year):
    # The scatter lookup searches pixel positions cached per draw and sorted by
    # x. It must answer exactly what a search over every point answers, and a
    # redraw (pan/zoom/resize) must drop the cached positions.
    import types
    import numpy as np
    from diive.gui.widgets.hover import _SCATTER_PICK_RADIUS
    from diive.gui.widgets.mpl_canvas import MplCanvas

    canvas = MplCanvas()
    ax = canvas.new_axes(1)[0]
    dv.plotting.ScatterXY(x=example_year["Tair_f"],
                          y=example_year["NEE_CUT_REF_f"]).plot(ax=ax)
    canvas.draw()
    coll = ax.collections[0]
    offs = np.asarray(coll.get_offsets(), float)
    hover = canvas.hover

    def brute_force(ev):
        pix = ax.transData.transform(offs)
        d2 = (pix[:, 0] - ev.x) ** 2 + (pix[:, 1] - ev.y) ** 2
        i = int(np.argmin(d2))
        return None if d2[i] > _SCATTER_PICK_RADIUS ** 2 else tuple(offs[i])

    rng = np.random.default_rng(1)
    bbox = ax.bbox
    events = []
    for px, py in zip(rng.uniform(bbox.x0, bbox.x1, 300), rng.uniform(bbox.y0, bbox.y1, 300)):
        xd, yd = ax.transData.inverted().transform((px, py))
        events.append(types.SimpleNamespace(inaxes=ax, xdata=xd, ydata=yd, x=px, y=py))
    answered = 0
    for ev in events:
        hit = hover._scatter_value(ax, coll, ev)
        expected = brute_force(ev)
        if expected is None:
            assert hit is None
        else:
            answered += 1
            assert (hit[0], hit[1]) == expected
    assert answered > 50  # the sample really exercised the hit path
    assert id(coll) in hover._scatter_cache

    # A zoom changes every pixel position: the draw clears the cache and the
    # next lookup answers for the new view.
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x0 + (x1 - x0) / 4)
    canvas.draw()
    assert hover._scatter_cache == {}
    j = int(np.argmin(np.abs(offs[:, 0] - (x0 + (x1 - x0) / 8))))
    pj = ax.transData.transform(offs[j])
    ev = types.SimpleNamespace(inaxes=ax, xdata=offs[j, 0], ydata=offs[j, 1], x=pj[0], y=pj[1])
    hx, hy, _, _ = hover._scatter_value(ax, coll, ev)
    assert (hx, hy) == brute_force(ev)


def test_overview_time_series_dates_and_markers(window):
    # The time series keeps its dated tick labels without a redraw hook, after
    # the render and after a zoom (the diel cycle is redrawn on zoom).
    overview = window._tabs[0]
    overview._on_select("NEE_CUT_REF_f")
    QApplication.processEvents()
    ts_ax = overview._shared_x_ax
    x0, x1 = ts_ax.get_xlim()
    for lim in (None, (x0 + (x1 - x0) * 0.3, x0 + (x1 - x0) * 0.6)):
        if lim is not None:
            ts_ax.set_xlim(*lim)
        overview.canvas.draw()
        ticks = ts_ax.xaxis.get_major_ticks()
        assert ticks and all(t.label1.get_visible() for t in ticks)

    # A long record draws no per-record markers, but a value with a gap on
    # both sides still gets one, since it has no line segment to show it.
    import numpy as np
    from matplotlib.figure import Figure
    idx = pd.date_range("2021-01-01", periods=6000, freq="30min")
    series = pd.Series(np.linspace(1.0, 2.0, len(idx)), index=idx, name="X")
    series.iloc[[100, 102]] = np.nan
    ax = Figure().add_subplot()
    overview._draw_panel(ax, series, "Time series")
    main, isolated = ax.get_lines()
    assert main.get_marker() in (None, "None")
    assert list(isolated.get_xdata()) == [idx[101]]
    assert isolated.get_marker() == "o"


def test_overview_time_series_drawn_thinned_but_hover_reads_every_record(window):
    # A long series is drawn thinned for its view, keeping every column's
    # extremes, while the hover still snaps to any record of the full series.
    import types
    import numpy as np
    overview = window._tabs[0]
    overview._on_select("NEE_CUT_REF_f")
    QApplication.processEvents()
    series = overview._df["NEE_CUT_REF_f"]
    ts_ax, line = overview._shared_x_ax, overview._ts_line
    assert line is not None and line in ts_ax.get_lines()
    full_x, full_y = line._diive_hover_xy
    assert len(full_y) == len(series)
    np.testing.assert_array_equal(full_y, series.to_numpy(float))
    drawn_y = np.asarray(line.get_ydata(orig=False), float)
    assert len(drawn_y) < len(series)
    assert np.nanmax(drawn_y) == series.max() and np.nanmin(drawn_y) == series.min()

    # Hover on a record the thinned line left out: exact value and time.
    drawn_x = set(np.asarray(line.get_xdata(orig=False), float))
    i = next(k for k in range(5000, len(full_x)) if full_x[k] not in drawn_x
             and np.isfinite(full_y[k]))
    px, py = ts_ax.transData.transform((full_x[i], full_y[i]))
    ev = types.SimpleNamespace(inaxes=ts_ax, xdata=full_x[i], ydata=full_y[i], x=px, y=py)
    hx, hy, text, _ = overview.canvas.hover._value_at(ts_ax, ev)
    assert (hx, hy) == (full_x[i], full_y[i])
    assert series.index[i].strftime("%Y-%m-%d %H:%M") in text

    # Zoomed in to a few days, the line holds every record of the window again.
    ts_ax.set_xlim(full_x[i] - 2, full_x[i] + 2)
    x_now = np.asarray(line.get_xdata(orig=False), float)
    in_window = full_x[(full_x >= full_x[i] - 2) & (full_x <= full_x[i] + 2)]
    assert set(in_window) <= set(x_now) and len(x_now) <= len(in_window) + 2


def test_overview_heatmap_is_an_image_with_hover_clamp_and_events(window):
    # The Overview heatmap is drawn as an image: hover reads its cells, zoom
    # clamps its date axis to the data, and event overlays still land on it.
    import types
    import numpy as np
    from matplotlib.collections import QuadMesh
    from matplotlib.image import AxesImage
    from diive.events import Event
    from diive.gui import events
    overview = window._tabs[0]
    overview._on_select("Tair_f")
    QApplication.processEvents()
    hm = overview._heatmap_ax
    image = hm.get_images()[0]
    assert isinstance(image, AxesImage)
    assert not any(isinstance(c, QuadMesh) for c in hm.collections)

    grid = overview._df["Tair_f"]
    xb, yb, vals = overview.canvas.hover._image_grid(image)
    ev = types.SimpleNamespace(inaxes=hm, xdata=0.5 * (xb[10] + xb[11]),
                               ydata=0.5 * (yb[40] + yb[41]), x=0, y=0)
    _, _, text, marker = overview.canvas.hover._value_at(hm, ev)
    assert marker is False and f"{vals[40, 10]:.4g}" in text
    # Row 40 is the 41st day of the record, column 10 its 05:00-05:30 slot.
    day = grid.index.normalize().unique()[40]
    assert day.strftime("%Y-%m-%d") in text

    # Zooming past the end of the record clamps the heatmap to the data.
    ts_ax = overview._shared_x_ax
    lo, hi = overview._heatmap_ylim
    ts_ax.set_xlim(hi - 20, hi + 200)
    assert hm.get_ylim() == (hi - 20, hi)

    # A period event draws its band on the heatmap's date axis.
    start = grid.index.min() + pd.Timedelta("20D")
    events.manager.add(Event("Graze", start, start + pd.Timedelta("3D"), category="grazing"))
    try:
        overview.refresh_events()
        hm = overview._heatmap_ax
        import matplotlib.dates as mdates
        spans = [p for p in hm.patches if abs(p.get_y() - mdates.date2num(start)) < 1e-6]
        assert spans, "no event band on the heatmap"
    finally:
        events.manager.clear()


def test_overview_event_overlays_sit_above_the_heatmap(window):
    # The heatmap image is drawn at a high zorder; the event overlays must be
    # drawn above it, not hidden under it, while the line panels keep theirs.
    import matplotlib.dates as mdates
    import numpy as np
    from diive.events import Event
    from diive.gui import events
    overview = window._tabs[0]
    overview._on_select("Tair_f")
    overview.varpanel.flush_pending()
    index = overview._df.index
    when = index[len(index) // 2].normalize()
    events.manager.add(Event("Swap", when, color="#00FF00"))
    try:
        overview.refresh_events()
        hm = overview._heatmap_ax
        image = hm.get_images()[0]
        marks = [ln for ln in hm.lines if ln.get_color() == "#00FF00"]
        assert marks and all(ln.get_zorder() > image.get_zorder() for ln in marks)
        ts_marks = [ln for ln in overview._shared_x_ax.lines
                    if ln.get_color() == "#00FF00"]
        assert ts_marks and all(ln.get_zorder() == 3 for ln in ts_marks)

        # And the line shows in the rendered heatmap.
        fig = overview.canvas.fig
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(int)
        _, py = hm.transData.transform((0, mdates.date2num(when)))
        row = buf.shape[0] - int(round(py))
        x0, x1 = (int(v) for v in hm.bbox.intervalx)
        band = buf[row - 2:row + 3, x0 + 2:x1 - 2].reshape(-1, 3)
        green = (band[:, 1] > 200) & (band[:, 0] < 60) & (band[:, 2] < 60)
        assert green.sum() > 10
    finally:
        events.manager.clear()


def test_overview_lays_out_at_laptop_size_and_after_resizes(window):
    # At a laptop-sized canvas the lower panels and the heatmap keep a usable
    # size instead of collapsing, and shrinking and growing the canvas again
    # restores them. The diel legend falls back to coloured month names when
    # its panel is too narrow for the full legend.
    import warnings
    from matplotlib.legend import Legend
    overview = window._tabs[0]
    canvas = overview.canvas

    def settle():
        QApplication.sendPostedEvents()
        QApplication.processEvents()
        if canvas._relayout_timer.isActive():
            canvas._relayout_timer.timeout.emit()
        QApplication.processEvents()

    def panels():
        canvas.fig.canvas.draw()
        return {ax.get_title(): (round(ax.bbox.width), round(ax.bbox.height))
                for ax in canvas.fig.axes if ax.get_title()}

    def diel_legends_shown():
        return [lg.get_visible() for lg in overview._diel_ax.get_children()
                if isinstance(lg, Legend)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        canvas._canvas.setFixedSize(1100, 700)
        settle()
        overview._on_select("NEE_CUT_REF_f")
        overview.varpanel.flush_pending()
        settle()
        boxes = panels()
        assert len(boxes) == 7
        assert all(w >= 100 and h >= 100 for w, h in boxes.values()), boxes
        assert diel_legends_shown() == [False, True]

        canvas._canvas.setFixedSize(900, 600)
        settle()
        boxes = panels()
        assert all(w >= 70 for w, _ in boxes.values()), boxes
        canvas._canvas.setFixedSize(1600, 1000)
        settle()
        boxes = panels()
        assert all(w >= 180 for w, _ in boxes.values()), boxes
        assert diel_legends_shown() == [True, False]
    assert not [w for w in caught if "collapsed" in str(w.message)]


def test_data_push_skips_hidden_tabs_until_shown(window):
    # A data change reaches only the visible tab; a hidden one catches up once,
    # with the current data, when it is shown.
    window._open_menu_tab("Time series")
    plot_tab = window._menu_tab_list[-1]
    received = []
    original = plot_tab.on_data_loaded
    plot_tab.on_data_loaded = lambda df, created=None: (received.append(df), original(df, created))
    window._tabwidget.setCurrentIndex(0)
    QApplication.processEvents()

    window._apply_range()
    window._apply_range()
    assert received == []
    assert plot_tab._data_stale

    window._tabwidget.setCurrentWidget(plot_tab.widget())
    assert len(received) == 1 and received[0] is window._data
    assert not plot_tab._data_stale

    # Pinning a stale tab first brings it up to date, so it freezes on the
    # data it would show now.
    window._tabwidget.setCurrentIndex(0)
    window._apply_range()
    window._toggle_pin(plot_tab)
    assert len(received) == 2 and not plot_tab._data_stale
    QApplication.processEvents()


def test_run_with_loading_renders_latest_request_once(app):
    from diive.gui.widgets.variable_panel import VariablePanel
    panel = VariablePanel()
    calls = []
    for name in ("A", "B", "C"):
        panel.run_with_loading(name, lambda n=name: calls.append(n))
    assert calls == []
    QApplication.processEvents()
    assert calls == ["C"]
    assert QApplication.overrideCursor() is None
    # flush_pending runs a queued render at once; the timer then has nothing left.
    panel.run_with_loading("D", lambda: calls.append("D"))
    panel.flush_pending()
    QApplication.processEvents()
    assert calls == ["C", "D"]
    assert QApplication.overrideCursor() is None


def test_debouncer_runs_once_after_a_burst(app):
    from PySide6.QtCore import QObject
    from diive.gui.widgets.debounce import Debouncer
    runs = []

    class _Owner(QObject):
        def slot(self):
            runs.append(1)

    owner = _Owner()
    deb = Debouncer(owner, owner.slot, ms=10_000)
    for value in range(5):
        deb.trigger(value)  # signal arguments are ignored
    assert runs == [] and deb.pending()
    deb.flush()
    assert runs == [1] and not deb.pending()
    deb.flush()  # nothing pending: no second run
    deb.trigger()
    deb.cancel()
    assert runs == [1] and not deb.pending()


def test_overview_zoom_recomputes_summaries_once_settled(window):
    # Pan/zoom steps only move the heatmap; the diel cycle and histogram are
    # rebuilt for the visible window once the view settles.
    overview = window._tabs[0]
    overview._on_select("NEE_CUT_REF_f")
    QApplication.processEvents()
    ts_ax, diel_ax = overview._shared_x_ax, overview._diel_ax
    diel_line = diel_ax.get_lines()[0]
    heat_ylim = overview._heatmap_ax.get_ylim()
    x0, x1 = ts_ax.get_xlim()
    for frac in (0.1, 0.2, 0.3):
        ts_ax.set_xlim(x0 + (x1 - x0) * frac, x0 + (x1 - x0) * (frac + 0.2))
    assert overview._heatmap_ax.get_ylim() != heat_ylim
    assert diel_ax.get_lines()[0] is diel_line
    assert overview._zoom_debounce.pending()
    overview._zoom_debounce.flush()
    assert diel_ax.get_lines()[0] is not diel_line


def test_overview_pan_repaint_restarts_the_settle_wait(window, monkeypatch):
    # A repaint slower than the settle time must not let the pending summary
    # refresh run between two pan steps: each finished repaint restarts it.
    overview = window._tabs[0]
    overview._on_select("NEE_CUT_REF_f")
    QApplication.processEvents()
    ts_ax = overview._shared_x_ax
    x0, x1 = ts_ax.get_xlim()
    restarts = []
    original = overview._zoom_debounce.trigger
    monkeypatch.setattr(overview._zoom_debounce, "trigger",
                        lambda *a: (restarts.append(1), original()))
    ts_ax.set_xlim(x0 + (x1 - x0) * 0.2, x0 + (x1 - x0) * 0.5)
    assert restarts == [1] and overview._zoom_debounce.pending()
    overview.canvas._canvas.draw()
    assert restarts == [1, 1] and overview._zoom_debounce.pending()
    overview._zoom_debounce.flush()
    overview.canvas._canvas.draw()  # nothing pending: no restart
    assert restarts == [1, 1] and not overview._zoom_debounce.pending()


def test_overview_select_draws_the_figure_once_when_the_hero_resizes(window, monkeypatch):
    # The hero band above the figure can change height per variable. The
    # canvas must take its new size before the figure is drawn, so a select
    # costs one figure draw, not a draw plus a relayout and a second draw.
    from matplotlib.figure import Figure
    overview = window._tabs[0]
    overview._on_select("NEE_CUT_REF_f")
    QApplication.processEvents()
    height_before = overview.canvas.height()
    hero, set_variable = overview.hero, overview.hero.set_variable

    def taller_for_this_variable(name, series):
        set_variable(name, series)
        hero.setMinimumHeight(hero.height() + 60)

    monkeypatch.setattr(hero, "set_variable", taller_for_this_variable)
    draws = []
    original = Figure.draw
    monkeypatch.setattr(Figure, "draw", lambda fig, r: (draws.append(1), original(fig, r))[1])
    overview._on_select("Tair_f")
    QApplication.processEvents()
    QApplication.processEvents()
    assert overview.canvas.height() < height_before
    assert overview._current == "Tair_f"
    assert len(draws) == 1


def test_timelag_tab_takes_any_lag_column(app):
    import numpy as np
    from diive.gui.tabs.timelag import TimeLagAnalysisTab
    ix = pd.date_range("2023-01-01", periods=480, freq="30min", name="TIMESTAMP_MIDDLE")
    rng = np.random.default_rng(42)
    lags = rng.choice([0.30, 0.35, 0.40, 0.45, 0.50, 0.55], size=480)
    tab = TimeLagAnalysisTab()
    tab.widget()

    # No EddyPro lag column: nothing is preselected, the user must pick one.
    tab.on_data_loaded(pd.DataFrame({"CO2": 400.0, "my_lag": lags + 1.0}, index=ix))
    assert tab.lag_col.currentIndex() == -1 and not tab.run_btn.isEnabled()
    assert "No EddyPro time lag column" in tab.results.toPlainText()
    tab.lag_col.setCurrentText("my_lag")
    assert tab.run_btn.isEnabled()
    assert tab.results.toPlainText().startswith("Time lag column: my_lag")
    tab.run_btn.click()
    assert tab.results.toPlainText().startswith("my_lag  ·  2023-01-01")
    assert "Peak lag:       1." in tab.results.toPlainText()  # lags 1.30-1.55
    assert len(tab.canvas.fig.axes) == 4

    # EddyPro FLUXNET lag columns come first and are preselected. The figure of
    # the other dataset goes, and the readout names the preselected column.
    tab.on_data_loaded(pd.DataFrame({"CO2": 400.0, "CO2_TLAG_ACTUAL": lags}, index=ix))
    assert tab.lag_col.currentText() == "CO2_TLAG_ACTUAL" and tab.run_btn.isEnabled()
    assert [tab.lag_col.itemText(i) for i in range(tab.lag_col.count())] == \
        ["CO2_TLAG_ACTUAL", "CO2"]
    assert tab.canvas.fig.axes == []
    assert tab.results.toPlainText().startswith("Time lag column: CO2_TLAG_ACTUAL")

    # The picked column is analysed, not its '{name}_TLAG_ACTUAL' namesake. A
    # failed run (constant values) leaves no figure of an earlier run behind.
    tab.run_btn.click()
    assert len(tab.canvas.fig.axes) == 4
    tab.lag_col.setCurrentText("CO2")
    tab.run_btn.click()
    assert tab.results.toPlainText().startswith("Analysis failed for CO2")
    assert tab.canvas.fig.axes == []

    # Same data pushed again (e.g. a column added elsewhere): the result stays.
    tab.lag_col.setCurrentText("CO2_TLAG_ACTUAL")
    tab.run_btn.click()
    df = pd.DataFrame({"CO2": 400.0, "CO2_TLAG_ACTUAL": lags, "new": 1.0}, index=ix)
    tab.on_data_loaded(df)
    assert len(tab.canvas.fig.axes) == 4

    # Non-string column labels work.
    tab.on_data_loaded(pd.DataFrame({5: lags}, index=ix))
    tab.lag_col.setCurrentText("5")
    tab.run_btn.click()
    assert tab.results.toPlainText().startswith("5  ·  ")
    assert len(tab.canvas.fig.axes) == 4


def test_combine_cmap_redraws_only_for_known_names(app):
    import numpy as np
    from diive.gui.tabs.combine_variables import CombineVariablesTab
    ix = pd.date_range("2023-01-01", periods=480, freq="30min", name="TIMESTAMP_MIDDLE")
    df = pd.DataFrame({"A": pd.Series(np.arange(480, dtype=float), index=ix)})
    tab = CombineVariablesTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._assign(1, "A")
    QApplication.processEvents()

    def cmap_name():
        # The heatmap is drawn as an image (as_image).
        return tab.slot1.canvas.fig.axes[0].get_images()[0].cmap.name

    tab.cmap_combo.setCurrentText("vir")  # half-typed: wait for a pause
    assert cmap_name() != "vir" and tab._cmap_debounce.pending()
    tab.cmap_combo.setCurrentText("viridis")  # a known name: redraw at once
    assert cmap_name() == "viridis" and not tab._cmap_debounce.pending()


def test_appearance_width_spin_applies_theme_once_settled(app):
    from PySide6.QtCore import QObject
    from diive.gui import theme
    from diive.gui.tabs.settings import SettingsTab

    class _Counter(QObject):
        count = 0

        def hit(self):
            self.count += 1

    saved = theme.manager.list_width
    settings = SettingsTab()
    settings.widget()
    counter = _Counter()
    theme.manager.changed.connect(counter.hit)
    try:
        start = settings.width_spin.value()
        for step in (10, 20, 30):
            settings.width_spin.setValue(start + step)
        assert theme.manager.list_width == start + 30  # the value is set at once
        assert counter.count == 0  # but the app-wide restyle waits
        settings._apply_debounce.flush()
        assert counter.count == 1
    finally:
        theme.manager.changed.disconnect(counter.hit)
        theme.manager.list_width = saved
        theme.manager.apply()


def test_canvas_resize_relayout_is_debounced(app):
    # The first resize after a render solves the layout at once (the render may
    # have run at a pre-show size); a burst of later resizes solves only once,
    # when the timer fires after the size has settled.
    from diive.gui.widgets.mpl_canvas import MplCanvas
    canvas = MplCanvas()
    solves = []
    canvas._solve_layout = lambda: solves.append(1)
    canvas.new_axes(1)
    canvas._on_resize(None)
    assert solves == [1]
    assert not canvas._relayout_timer.isActive()
    for _ in range(5):
        canvas._on_resize(None)
    assert solves == [1]
    assert canvas._relayout_timer.isActive()
    canvas._relayout_timer.timeout.emit()
    assert solves == [1, 1]


def test_canvas_leaves_an_empty_figure_and_a_stale_idle_draw_alone(app):
    # A resize while the figure is cleared for a new render has nothing to lay
    # out, and keeps the "first resize after a render" solve for later. An idle
    # draw queued before a synchronous draw() would only repeat that draw.
    from matplotlib.figure import Figure
    from diive.gui.widgets.mpl_canvas import MplCanvas
    canvas = MplCanvas()
    solves = []
    canvas._solve_layout = lambda: solves.append(1)
    canvas.reset_layout()
    canvas._on_resize(None)
    assert solves == [] and canvas._fresh_layout
    canvas.fig.add_subplot()
    canvas._on_resize(None)
    assert solves == [1]

    draws = []
    canvas.fig.draw = lambda r: (draws.append(1), Figure.draw(canvas.fig, r))[1]
    canvas.draw_idle()
    canvas.draw()
    QApplication.processEvents()
    assert draws == [1]


def _shown_line_canvas():
    """A shown MplCanvas with one rendered line plot, plus a list that records
    the widget size of every real (Agg) render of its figure canvas."""
    from diive.gui.widgets.mpl_canvas import MplCanvas
    canvas = MplCanvas(show_toolbar=False)
    # A slow test run must not let the settle timer fire mid-burst.
    canvas._relayout_timer.setInterval(60_000)
    canvas.resize(500, 350)
    canvas.show()
    ax = canvas.new_axes(1)[0]
    ax.plot(range(50), color="black", linewidth=3)
    canvas.draw()
    QApplication.processEvents()
    fc = canvas._canvas
    renders = []
    orig_draw = fc.draw
    fc.draw = lambda: (renders.append((fc.width(), fc.height())), orig_draw())[1]
    return canvas, fc, renders


def _pump():
    for _ in range(3):
        QApplication.sendPostedEvents()
        QApplication.processEvents()


def test_canvas_resize_burst_renders_once_when_settled(app):
    # The first resize after a render still renders at once (it may be the
    # first real size), later resizes paint the last frame scaled, and one
    # render at the settled size follows when the timer fires.
    canvas, fc, renders = _shown_line_canvas()
    try:
        w0, h0 = fc.width(), fc.height()
        fc.resize(w0 + 40, h0 + 20)
        _pump()
        assert renders == [(w0 + 40, h0 + 20)]
        assert not canvas._relayout_timer.isActive()

        renderer = fc.renderer
        for i in range(1, 6):
            fc.resize(w0 + 40 + 10 * i, h0 + 20 + 5 * i)
            _pump()
        assert renders == [(w0 + 40, h0 + 20)]  # nothing rendered per event
        assert canvas._relayout_timer.isActive()
        # The paint shows the scaled last frame (the black line), not an
        # empty or mismatched Agg buffer, and nothing replaced that buffer.
        shot = fc.grab().toImage()
        assert any(shot.pixelColor(x, y).lightness() < 60
                   for x in range(0, shot.width(), 4)
                   for y in range(0, shot.height(), 4))
        assert fc.renderer is renderer
        # The hover leaves the stale background alone until the settle render.
        canvas.hover._visible = True
        canvas.hover._hide()
        assert fc.renderer is renderer

        canvas._relayout_timer.timeout.emit()
        _pump()
        final = (fc.width(), fc.height())
        assert renders == [(w0 + 40, h0 + 20), final]
        assert (fc.renderer.width, fc.renderer.height) == (
            round(final[0] * fc.device_pixel_ratio),
            round(final[1] * fc.device_pixel_ratio))
        assert fc._last_frame is None
        assert canvas.hover._bg_matches()  # re-cached for the settled size
    finally:
        canvas.close()


def test_canvas_resize_renders_on_paint_if_the_settle_never_comes(app):
    # A deferred resize must not leave the canvas stale for good: with the
    # settle timer stopped, the next paint renders at the current size.
    canvas, fc, renders = _shown_line_canvas()
    try:
        w0, h0 = fc.width(), fc.height()
        fc.resize(w0 + 30, h0 + 30)
        _pump()
        fc.resize(w0 + 60, h0 + 60)
        _pump()
        assert len(renders) == 1 and fc._last_frame is not None
        canvas._relayout_timer.stop()
        fc.grab()
        assert renders[-1] == (w0 + 60, h0 + 60)
        assert fc._last_frame is None
    finally:
        canvas.close()


def test_save_dpi_spinbox(app):
    # The canvas exposes a Save-DPI spinbox (default 150) whose value the
    # Save action passes through to savefig.
    import matplotlib as mpl
    from diive.gui.widgets.mpl_canvas import MplCanvas
    canvas = MplCanvas()
    assert canvas.save_dpi() == 150
    canvas._dpi_spin.setValue(300)
    assert canvas.save_dpi() == 300
    # The toolbar's save_figure sets savefig.dpi from the spinbox while saving.
    captured = {}

    def fake_save(*args, **kwargs):
        captured["dpi"] = mpl.rcParams["savefig.dpi"]

    canvas._canvas.figure.savefig = fake_save
    # Drive the toolbar override directly (no file dialog): patch the base save.
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
    orig = NavigationToolbar2QT.save_figure
    NavigationToolbar2QT.save_figure = lambda self, *a: mpl.rcParams["savefig.dpi"]
    try:
        result = canvas._toolbar.save_figure()
    finally:
        NavigationToolbar2QT.save_figure = orig
    assert result == 300  # the elevated DPI was active during the base save
    assert mpl.rcParams["savefig.dpi"] != 300  # restored afterwards


def test_feature_engineer_index_only(window):
    import time
    # Timestamp + record-number features need no selected variables (they derive
    # from the index); created features are listed explicitly.
    window._open_menu_tab("Feature engineering")
    tab = window._menu_tab_list[-1]
    assert tab.selected.count() == 0  # nothing selected
    tab.ts_cb.setChecked(True)
    tab.rec_cb.setChecked(True)
    tab._run()
    for _ in range(200):
        QApplication.processEvents()
        time.sleep(0.02)
        if tab._created_df is not None:
            break
    assert tab._created_df is not None
    n = len(tab._created_df.columns)
    assert n > 0
    assert tab.created_list.count() == n  # explicit "newly created" list populated
    assert tab.add_btn.isEnabled()


@pytest.fixture
def configured_site():
    """Project settings with a site (the flux chain refuses to run or copy its
    script without one), restored afterwards."""
    from diive.gui import site
    snap = site.manager.as_dict()
    site.manager.update(name="X", latitude=47.42, longitude=8.49, elevation=0.0,
                        utc_offset=1)
    yield site.manager
    site.manager.load_dict(snap)


def test_flux_chain_tab_level31(app, configured_site):
    # The flux chain needs real EddyPro-FLUXNET input (FC, USTAR, *_TEST cols),
    # so load the dedicated EC example dataset (one month for speed).
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()  # build
    tab.on_data_loaded(df)
    assert tab.fluxcol.currentText() == "FC"  # default flux column detected
    # TA is picked where it starts a name part, not inside FC_STAGE1 or USTAR (L394).
    assert "FC_STAGE1" in df.columns
    for combo in (tab.mds_ta, tab.l33_ta):
        assert f"_{'TA'}" in f"_{combo.currentText().upper()}", combo.currentText()
    # Params carry their library docstring as a tooltip.
    assert "latitude" in tab.site_lat.toolTip().lower()

    # Copy-Python emits runnable composable code matching what Run does (through L3.1).
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "init_flux_data(" in code and "run_level2(" in code and "run_level31(" in code

    # Run Level 2 -> Level 3.1 (synchronous core) and render into the canvas.
    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(), tab._level31_kwargs())
    assert data.filteredseries is not None
    assert data.filteredseries.dropna().count() > 0
    # The storage-corrected L3.1 column exists in the working dataframe.
    assert any("L3.1" in str(c) for c in data.fpc_df.columns)
    tab._on_done(data)
    QApplication.processEvents()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]


def test_flux_chain_tab_storage_outlier_screen(app, configured_site):
    # The storage outlier screen follows the library default of the flux (on for FC, off
    # for LE and H) until the user clicks it. The choice is kept per flux.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"].copy()
    spike = df.index[df["SC_SINGLE"].notna() & df["FC"].notna()][100]
    df.loc[spike, "SC_SINGLE"] = 300.0  # outside -100 to 70
    df = df.assign(LE=50.0, H=50.0, TAU=-0.1)  # only the names matter here

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)
    assert tab.fluxcol.currentText() == "FC"
    assert tab.l31_screen.isChecked() and tab.l31_screen.isEnabled()
    assert "-100 to 70" in tab.l31_screen_note.text()
    assert "screen_storage_outliers" not in tab._level31_kwargs()  # the library default
    assert "screen_storage_outliers" not in tab._code()

    for flux in ("LE", "H"):
        tab.fluxcol.setCurrentText(flux)
        assert not tab.l31_screen.isChecked() and tab.l31_screen.isEnabled()
        assert "screen_storage_outliers" not in tab._level31_kwargs()
    tab.fluxcol.setCurrentText("TAU")  # no range for this storage term
    assert not tab.l31_screen.isChecked() and not tab.l31_screen.isEnabled()
    assert "screen_storage_outliers" not in tab._level31_kwargs()

    # A choice reaches the library call and the script, for its flux only.
    tab.fluxcol.setCurrentText("LE")
    tab.l31_screen.click()
    assert tab._level31_kwargs()["screen_storage_outliers"] is True
    assert "screen_storage_outliers=True" in tab._code()
    tab.fluxcol.setCurrentText("H")
    assert not tab.l31_screen.isChecked()
    tab.fluxcol.setCurrentText("FC")
    assert tab.l31_screen.isChecked()

    # The screen changes the flux of the record with the wrong storage value.
    def nee():
        return tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                            tab._level31_kwargs())
    on = nee()
    tab.l31_screen.click()
    assert tab._level31_kwargs()["screen_storage_outliers"] is False
    off = nee()
    assert on.levels.level31.screen_storage_outliers is True
    assert off.levels.level31.screen_storage_outliers is False
    col = off.levels.flux_corrected_col
    at = on.fpc_df.index[df.index.get_loc(spike)]
    assert off.fpc_df.loc[at, col] == pytest.approx(off.full_df.loc[at, "FC"] + 300.0)
    assert abs(on.fpc_df.loc[at, col] - on.full_df.loc[at, "FC"]) < 70

    # Without a storage term there is nothing to screen.
    tab.l31_zero.setChecked(True)
    assert not tab.l31_screen.isEnabled()
    assert "screen_storage_outliers" not in tab._level31_kwargs()
    tab.l31_zero.setChecked(False)
    assert tab._level31_kwargs()["screen_storage_outliers"] is False

    # New columns in the dataset keep the choices, and so does the project.
    tab.on_data_loaded(df.assign(NEWCOL=1.0))
    assert tab._l31_screen_user == {"LE": True, "FC": False}
    assert not tab.l31_screen.isChecked()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(tab.save_state())
    assert not tab2.l31_screen.isChecked()
    tab2.fluxcol.setCurrentText("LE")
    assert tab2._level31_kwargs()["screen_storage_outliers"] is True
    # A project saved before the option follows the library default.
    old = tab.save_state()
    del old["controls"]["l31_screen"]
    tab2.restore_state(old)
    assert tab2.fluxcol.currentText() == "FC" and tab2.l31_screen.isChecked()


def test_flux_chain_tab_level32(app, configured_site):
    # L3.2 chain: add outlier steps via the registry, run through make_level32_detector
    # + run_level32, and surface the overall QCF separately.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams, ZScoreParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)
    # Build a two-step L3.2 chain (as the picker would).
    tab._steps = [HampelParams().step(), ZScoreParams().step()]
    tab._update_run_label()
    assert "3.2" in tab.run_btn.text()

    # Copy-Python now renders the L3.2 composable chain.
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "make_level32_detector" in code and "run_level32(" in code
    assert code.count("sod.addflag()") == 3  # the flux limits (default) and two steps

    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps)
    assert getattr(data.levels, "level32_qcf", None) is not None
    assert any("L3.2" in str(c) for c in data.fpc_df.columns)
    tab._on_done(data)
    QApplication.processEvents()
    assert "QCF" in tab.summary.toPlainText()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]

    # Steps round-trip through save/restore (project persistence).
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._steps == tab._steps
    assert tab2.l32_steps_list.count() == 2


def test_flux_chain_tab_flux_limits(app, configured_site):
    # The absolute flux limits (FluxIT) are the first test of Level 3.2, on by default.
    # They read the flux without its storage term.
    from diive.flux.postprocessingchain import FluxConfig
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"].copy()
    df["FCH4"] = 0.01  # a flux without limits
    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)

    assert tab.l32_limits.isChecked() is FluxConfig.outlier_absolute_limits is True
    assert "-100 to 70" in tab.l32_limits_note.text()
    assert tab._level32_steps() == []  # Level 3.2 needs a step of the user
    abslim = {"method": "flag_outliers_abslim_test", "kwargs": {"minval": -1e6, "maxval": 1e6}}
    tab._steps = [abslim]  # rejects nothing, so only the limits can remove a record
    limits = {"method": "flag_flux_limits", "kwargs": {}}
    assert tab._level32_steps() == [limits, abslim]
    assert tab._level_plan(3)["steps"] == [limits, abslim]

    # The script imports the function and calls it before the user's step.
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "flag_flux_limits, run_level32" in code
    assert code.index("if flag_flux_limits(data, sod):") < code.index("sod.flag_outliers_abslim")

    # A record that the Level 2 tests accept, moved outside the limits.
    ik, l2, l31 = tab._init_kwargs(), tab._level2_settings(), tab._level31_kwargs()
    good = tab._compute(df, ik, l2, l31, tab._level32_steps()).filteredseries.dropna().index[50]
    pos = tab._compute(df, ik, l2, l31).fpc_df.index.get_loc(good)
    df.iloc[pos, df.columns.get_loc("FC")] = 200.0
    on = tab._compute(df, ik, l2, l31, tab._level32_steps())
    tab.l32_limits.setChecked(False)
    assert tab._level32_steps() == [abslim]
    assert "flag_flux_limits" not in tab._code()
    off = tab._compute(df, ik, l2, l31, tab._level32_steps())
    assert pd.isna(on.filteredseries.loc[good])
    assert off.filteredseries.loc[good] > 100
    # Only records outside the limits are removed.
    removed = off.filteredseries.notna() & on.filteredseries.isna()
    assert not on.full_df.loc[removed[removed].index, "FC"].between(-100, 70).any()

    # The single-level run gives the same result as the full run.
    base = tab._compute(df, ik, l2, l31)
    tab.l32_limits.setChecked(True)
    done = []
    tab._sig.level_done.connect(done.append)
    tab._level_worker(tab._level_plan(3), base, df)
    QApplication.processEvents()
    pd.testing.assert_series_equal(done[0][0].filteredseries, on.filteredseries)

    # A flux without limits is not tested.
    tab.fluxcol.setCurrentText("FCH4")
    assert not tab.l32_limits.isEnabled()
    assert tab._level32_steps() == [abslim]
    tab.fluxcol.setCurrentText("FC")
    assert tab.l32_limits.isEnabled() and tab._level32_steps() == [limits, abslim]

    # Projects: the choice is saved. A project saved before the option had no limits test.
    tab.l32_limits.setChecked(False)
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._level32_steps() == [abslim]
    tab.l32_limits.setChecked(True)
    tab2.restore_state(tab.save_state())
    assert tab2._level32_steps() == [limits, abslim]
    old = tab.save_state()
    del old["controls"]["l32_limits"]
    tab2.restore_state(old)
    assert tab2._level32_steps() == [abslim]


def test_stepwise_screening_tab(app):
    # Chain outlier tests on one variable: per-step removals, a separate QCF, and
    # commit of flags + QCF + filtered series.
    import diive as dv
    from diive.gui.tabs.stepwise import StepwiseScreeningTab
    from diive.gui.widgets.stepwise_method_params import HampelParams, ZScoreParams

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-01-01", periods=48 * 20, freq="30min",
        trend_slope=0.01, seasonal_strength=9, noise_level=2, outlier_fraction=0.1)
    df.index.name = "TIMESTAMP_END"

    tab = StepwiseScreeningTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("observed_value")

    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))

    tab._steps = [HampelParams().step(), ZScoreParams().step()]
    # Drive the worker synchronously (signals deliver in-thread under the test app).
    # configured=True so SW_IN_POT is computed and the report gets day/night.
    tab._worker(df, "observed_value", tab._steps, tab._coords(), True, tab._run_id)
    QApplication.processEvents()

    # Cards mirror the chain; the run carries per-step removals + detection bounds.
    assert len(tab._step_cards) == 2
    assert len(tab._payload["removed"]) == 2
    assert len(tab._payload["bounds"]) == 2
    # The screening report is built (overall + day/night) and shown in the panel.
    report = tab._payload["report"]
    assert "STEPWISE SCREENING REPORT" in report
    assert "OVERALL" in report and "DAYTIME" in report and "NIGHTTIME" in report
    assert tab.report_text.toPlainText() == report
    assert tab.report_copy_btn.isEnabled()

    # A stale worker result (run id != current) is ignored, so out-of-order
    # thread completions can't overwrite the payload with the wrong run.
    good = tab._payload
    tab._on_done({"run_id": tab._run_id + 1})
    assert tab._payload is good
    # Per-step removal counts must sum to the overall total: addflag mutates the
    # cleaned series in place, so a missing per-step copy would alias it and make
    # later steps report 0 removed even though points were dropped.
    det = tab._payload["detector"]
    total = int(det.series_hires_orig.notna().sum() - det.series_hires_cleaned.notna().sum())
    assert sum(len(idx) for idx in tab._payload["removed"]) == total
    assert "QCF" in tab.qcf_label.text()
    assert tab.add_btn.isEnabled()
    assert tab.copy_btn.isEnabled()
    # Selecting a card re-renders (with the limit band on) without error.
    tab.limits_cb.setChecked(True)
    tab._select_step(0)
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]

    # The Copy-Python provider returns a valid, runnable script.
    code = tab._code_provider()
    compile(code, "<gen>", "exec")

    # Editing a step in place round-trips its kwargs back into the param widget.
    edited = HampelParams()
    edited.load(tab._steps[0]["kwargs"])
    assert edited.kwargs()["n_sigma"] == tab._steps[0]["kwargs"]["n_sigma"]

    # The step editor builds exactly one param form (no ghost form left behind,
    # the cause of the overlapping-labels bug) and seeds it from the step.
    from diive.gui.widgets.stepwise_cards import StepEditorDialog
    dlg = StepEditorDialog(step=tab._steps[0])
    assert dlg._param_box.count() == 1
    assert dlg.step()["method"] == tab._steps[0]["method"]
    dlg.deleteLater()

    # Commit emits the flags + a clean QCF flag + the QCF-filtered series, index-aligned.
    tab._add_to_dataset()
    cols = list(emitted["df"].columns)
    assert any(str(c).endswith("_STEPWISE_QCF") for c in cols)          # filtered series
    assert any(str(c) == "FLAG_STEPWISE_observed_value_QCF" for c in cols)  # overall flag
    assert sum(str(c).endswith("_TEST") for c in cols) == 2             # one flag per step
    assert emitted["df"].index.equals(df.index)                        # aligns on merge

    # Toggling a step off skips it in the chain: it contributes no removals, the
    # per-step lists stay aligned to the cards, and the total still adds up.
    tab._steps[0]["enabled"] = False
    tab._worker(df, "observed_value", tab._steps, tab._coords(), True, tab._run_id)
    QApplication.processEvents()
    assert len(tab._payload["removed"]) == 2
    assert len(tab._payload["removed"][0]) == 0           # disabled step removes nothing
    det = tab._payload["detector"]
    total = int(det.series_hires_orig.notna().sum() - det.series_hires_cleaned.notna().sum())
    assert sum(len(idx) for idx in tab._payload["removed"]) == total


def test_stepwise_screening_corrections(app):
    # The corrections phase: the measurement is auto-detected from the variable
    # name and gates which corrections appear (radiation zero offset only for SW/
    # PPFD); enabled corrections produce a corrected column and feed the script.
    import diive as dv
    from diive.gui.tabs.stepwise import StepwiseScreeningTab
    from diive.gui.widgets.stepwise_method_params import ZScoreParams
    from diive.gui import site

    site.manager.update(author="t", description="", name="X", latitude=47.4,
                        longitude=8.5, elevation=500, utc_offset=1)

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-06-01", periods=48 * 10, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.05)
    df = df.rename(columns={"observed_value": "SW_IN_T1_2_1"})
    df.index.name = "TIMESTAMP_END"

    tab = StepwiseScreeningTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("SW_IN_T1_2_1")

    # SW is detected from the name; the radiation zero-offset correction (only
    # meaningful for radiation) is offered, and the generic ones too.
    assert tab.meas_combo.currentData() == "SW"
    assert tab.corrections_panel.measurement() == "SW"
    assert "radiation_zero_offset" in tab.corrections_panel._rows
    assert "setto_max" in tab.corrections_panel._rows

    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))

    # Corrections run standalone (no outlier steps) on the raw series. They apply
    # only on Run — editing the rows just marks the run pending.
    tab.corrections_panel._rows["radiation_zero_offset"].enable.setChecked(True)
    rmax = tab.corrections_panel._rows["setto_max"]
    rmax.enable.setChecked(True)
    rmax.threshold.setValue(800)
    assert tab._corrected is None                          # not applied until Run
    assert tab.run_corrections_btn.text().endswith("•")    # pending indicator
    tab.run_corrections_btn.click()
    QApplication.processEvents()
    assert tab._corrected is not None
    assert list(tab._result_df.columns) == ["SW_IN_T1_2_1_CORRECTED"]
    assert tab.add_btn.isEnabled()
    assert tab.run_corrections_btn.text().endswith("•") is False  # cleared after run
    # No outlier steps -> no reproducible chain script yet.
    assert tab.copy_btn.isEnabled() is False

    # With an outlier step, the QCF columns + the corrected column are all
    # emitted, and the generated script includes the corrections block.
    tab._steps = [ZScoreParams().step()]
    tab._worker(df, "SW_IN_T1_2_1", tab._steps, tab._coords(), True, tab._run_id)
    QApplication.processEvents()
    cols = list(tab._result_df.columns)
    assert any(c.endswith("_CORRECTED") for c in cols)
    assert any(c.endswith("_STEPWISE_QCF") for c in cols)
    code = tab._code_provider()
    compile(code, "<gen>", "exec")
    assert "corrected = cleaned.copy()" in code
    assert "remove_nighttime_zero_offset" in code

    # Switching to a non-radiation measurement drops the radiation correction.
    idx = tab.meas_combo.findData("TA")
    tab.meas_combo.setCurrentIndex(idx)
    QApplication.processEvents()
    assert "radiation_zero_offset" not in tab.corrections_panel._rows
    assert "setto_max" in tab.corrections_panel._rows


def test_stepwise_screening_discards_a_run_for_the_previous_variable(app):
    """L92: switching variable mid-run must invalidate the run in flight.

    `_show_variable` cleared the stored results and its docstring said the prior run
    "is now stale", but it never bumped `_run_id` — so a worker started on the previous
    variable still carried the matching id and `_on_done` adopted its result onto the
    new one. G2's bug, in the tab the review cites as the correct run_id pattern.

    The handler is called directly rather than through a signal: Qt swallows an
    exception raised inside a slot, so a signal-driven version could pass over a crash.
    """
    import threading

    import diive as dv
    from diive.gui.tabs.stepwise import StepwiseScreeningTab
    from diive.gui.widgets.stepwise_method_params import ZScoreParams

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-01-01", periods=48 * 5, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.05)
    df.index.name = "TIMESTAMP_END"
    df["other_value"] = df["observed_value"] * 2.0

    tab = StepwiseScreeningTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("observed_value")
    tab._steps = [ZScoreParams().step()]

    entered, release = threading.Event(), threading.Event()

    def blocking_worker(*args):
        entered.set()
        release.wait(10)

    tab._worker = blocking_worker
    tab.run_outliers_btn.click()
    assert entered.wait(10)
    stale_id = tab._run_id                      # the id the in-flight run carries

    tab._select("other_value")                  # user switches variable mid-run
    assert tab._var == "other_value"
    assert tab._run_id != stale_id, "switching variable must invalidate the run in flight"

    # The stale result arrives afterwards and must be dropped, not adopted.
    tab._on_done({"run_id": stale_id, "series": df["observed_value"], "flag": None})
    assert tab._result_df is None
    assert tab._var == "other_value"
    release.set()


def test_stepwise_screening_runs_one_chain_at_a_time(app):
    """Rapid Run clicks must not stack CPU-heavy worker threads. The run id already
    discards a superseded *result*, but every extra click still started a thread
    that ran the whole chain for nothing (`WorkerRunner` guards the other tabs)."""
    import threading

    import diive as dv
    from diive.gui.tabs.stepwise import StepwiseScreeningTab
    from diive.gui.widgets.stepwise_method_params import ZScoreParams

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-01-01", periods=48 * 5, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.05)
    df.index.name = "TIMESTAMP_END"

    tab = StepwiseScreeningTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("observed_value")
    tab._steps = [ZScoreParams().step()]

    # Stand-in worker that blocks inside the thread, so the run stays in flight
    # for as long as the test needs — no sleeps, no timing assumptions.
    entered, release = threading.Event(), threading.Event()
    spawned = []

    def blocking_worker(*args):
        spawned.append(args[-1])  # the run id the thread was started with
        entered.set()
        release.wait(10)

    tab._worker = blocking_worker

    tab.run_outliers_btn.click()
    assert entered.wait(10)                 # the first run is inside the worker
    assert tab._running

    run_id = tab._run_id
    tab.run_outliers_btn.click()            # a second click while it runs
    tab.run_outliers_btn.click()
    assert spawned == [run_id]              # ... started no further thread
    assert tab._run_id == run_id            # ... and no further run

    # The guard is released when the result is handled, stale ones included.
    tab._on_done({"run_id": run_id - 1})
    assert not tab._running
    tab.run_outliers_btn.click()
    assert entered.wait(10)
    assert len(spawned) == 2
    release.set()


def test_stepwise_screening_tab_keeps_the_base_path(app):
    """The Stepwise screening tab runs the base implementation of every seam the
    Meteo tab overrides, and its worker still screens the working frame itself
    (a StepwiseOutlierDetection on the input index), not the library class."""
    from diive.gui.tabs._screening_base import ScreeningTabBase
    from diive.gui.tabs.stepwise import StepwiseScreeningTab
    from diive.gui.widgets.stepwise_method_params import ZScoreParams
    from diive.preprocessing.outlier_detection import StepwiseOutlierDetection

    for seam in ("_chain_input", "_run_chain", "_compute_corrected", "_raw_series",
                 "_display_lines", "_display_heatmap", "_emit_frame"):
        assert getattr(StepwiseScreeningTab, seam) is getattr(ScreeningTabBase, seam), seam

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-01-01", periods=48 * 5, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.05)
    df.index.name = "TIMESTAMP_END"
    tab = StepwiseScreeningTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("observed_value")
    tab._steps = [ZScoreParams().step()]
    assert tab._chain_input() is tab._df
    tab._worker(tab._chain_input(), "observed_value", tab._steps, tab._coords(), False,
                tab._run_id)
    QApplication.processEvents()
    assert isinstance(tab._payload["detector"], StepwiseOutlierDetection)
    assert "mscr" not in tab._payload
    assert tab._payload["detector"].series_hires_orig.index.equals(df.index)
    assert tab._result_df.index.equals(df.index)


def _meteo_download(segments, field="TA_T1_2_1", spikes=()):
    """A database download (data_detailed frame) of *segments* [(freq, span), ...]
    one after the other, TIMESTAMP_END index and tag columns, as the Database
    explorer hands it over."""
    import numpy as np
    from diive.core.io.db.influx.common import TAGS

    parts, t = [], pd.Timestamp("2021-07-01 00:00")
    for freq, span in segments:
        idx = pd.date_range(t + pd.Timedelta(freq), t + pd.Timedelta(span), freq=freq)
        part = pd.DataFrame(dict(site="CH-XYZ", varname=field, units="degC",
                                 raw_varname="TA_raw", raw_units="degC", hpos="T1",
                                 vpos="2", repl="1", data_raw_freq=freq, freq=freq,
                                 filegroup="meteo", config_filetype="TEST",
                                 data_version="raw", gain="1", offset="0"), index=idx)
        parts.append(part)
        t = idx[-1]
    df = pd.concat(parts)
    hour = df.index.hour.to_numpy() + df.index.minute.to_numpy() / 60
    df[field] = (15 + 5 * np.sin(2 * np.pi * (hour - 9) / 24)
                 + np.random.default_rng(42).normal(0, 0.2, len(df)))
    for ts in spikes:
        df.loc[pd.Timestamp(ts), field] = 80.0
    df.index = pd.DatetimeIndex(df.index.to_numpy(), name="TIMESTAMP_END")
    return df[[c for c in TAGS if c in df.columns] + [field]]


def _staged_meteo_tab(frame, field="TA_T1_2_1"):
    """A Meteo screening tab with a 30-min working dataset and *frame* staged."""
    from diive.gui import site
    from diive.gui.tabs.meteo_screening import MeteoScreeningTab

    site.manager.update(name="X", latitude=47.29, longitude=7.73, elevation=0.0,
                        utc_offset=1)
    dataset = pd.DataFrame(
        {"x": 1.0}, index=pd.date_range("2021-06-30 00:15", "2021-07-10 23:45",
                                        freq="30min", name="TIMESTAMP_MIDDLE"))
    tab = MeteoScreeningTab()
    tab.widget()
    tab.on_data_loaded(dataset)
    tab.load_staged({"data_detailed": {field: frame}, "field": field,
                     "measurement": "TA", "bucket": "ch-xyz_raw",
                     "data_version": "raw", "utc_offset": 1})
    _wait_for_worker(tab)
    return tab


def _run_meteo_chain(tab, steps):
    """Run *steps* through the tab's worker synchronously (as the stepwise tests do)."""
    tab._steps = steps
    tab._worker(tab._chain_input(), tab._var, tab._steps, tab._coords(), True, tab._run_id)
    QApplication.processEvents()


@pytest.mark.parametrize("segments, n_records, resolutions", [
    ([("10min", "2D")], 288, "10min"),
    ([("10min", "2D"), ("1min", "1D")], 288 + 1440, "10min and 1min"),
])
def test_meteo_screening_tab_end_to_end(app, segments, n_records, resolutions):
    """Stage a download, run a chain with absolute limits, correct, resample and
    add: the tab runs StepwiseMeteoScreeningDb and every record is kept."""
    from diive.core.metadata import ATTRS_KEY
    from diive.gui.widgets.stepwise_method_params import AbsLimParams, HampelParams
    from diive.preprocessing.qaqc.meteoscreening import StepwiseMeteoScreeningDb

    field = "TA_T1_2_1"
    spikes = ["2021-07-01 13:00", "2021-07-02 02:00"]
    frame = _meteo_download(segments, spikes=spikes)
    tab = _staged_meteo_tab(frame)

    # Status line: records and resolutions from the library, not grid slots.
    assert isinstance(tab._mscr, StepwiseMeteoScreeningDb)
    assert f"({n_records} records at {resolutions}," in tab.status.text()
    assert tab._var == field and list(tab._df.columns) == [field]
    assert tab._df[field].notna().sum() == n_records

    lim = AbsLimParams()
    lim.maxval.setValue(50.0)
    hampel = HampelParams()
    hampel.window.setValue(48)
    hampel.dn_cb.setChecked(True)
    _run_meteo_chain(tab, [lim.step(), hampel.step()])

    payload = tab._payload
    assert payload is not None and payload["mscr"] is not tab._mscr  # a copy was screened
    removed = payload["removed"]
    assert len(removed) == 2
    # Absolute limits removed exactly the two planted spikes (at their END - grid/2).
    grid_half = pd.Timedelta(tab._df.index.freq) / 2
    assert sorted(removed[0] + grid_half) == [pd.Timestamp(t) for t in spikes]
    # The QCF counts records, not grid slots.
    qcf = payload["qcf"]
    assert int(qcf.flagqcf.notna().sum()) == n_records
    assert "STEPWISE SCREENING REPORT" in tab.report_text.toPlainText()
    if len(segments) > 1:
        assert payload["bounds"][1] == (None, None)  # Hampel ran per resolution period
    # Per-step highlight + limit lines + the lazy heatmap pages all render.
    tab.limits_cb.setChecked(True)
    for i in (0, 1):
        tab._select_step(i)
        tab._select_step(i)
    for page in (1, 2, 0):
        tab._preview_tabs.set_page(page)
        QApplication.processEvents()
    for canvas in tab._page_canvases:
        assert canvas.fig.axes
        assert not [t for a in canvas.fig.axes for t in a.texts
                    if "Cannot plot" in t.get_text()]

    # Corrections go through the library class; empty grid slots stay empty.
    row = tab.corrections_panel._rows["setto_max"]
    row.enable.setChecked(True)
    row.threshold.setValue(19.0)
    tab.run_corrections_btn.click()
    QApplication.processEvents()
    corrected = tab._corrected
    assert corrected is not None and corrected.max() == 19.0
    assert int(corrected.notna().sum()) == n_records - int((qcf.flagqcf == 2).sum())

    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab._freq.setCurrentText("30min")
    tab._agg.setCurrentText("mean")
    tab._mincounts.setValue(0.5)  # a period missing one 10-min record keeps 2/3
    assert tab.add_btn.isEnabled()
    tab.add_btn.click()
    out = emitted["df"]
    assert list(out.columns) == [field]
    assert out.index.name == "TIMESTAMP_MIDDLE" and out.index.freqstr == "30min"
    assert out.index[0] == pd.Timestamp("2021-07-01 00:15")
    assert out[field].max() <= 19.0
    # Every period of the download is filled, the coarse era included.
    assert int(out[field].notna().sum()) == len(out)
    history = out.attrs[ATTRS_KEY][field]
    # The download's tags, not the ones resample() rewrote.
    assert history["params"]["freq"] == ("10min" if len(segments) == 1 else "10min,1min")
    assert history["params"]["data_version"] == "raw"


def test_meteo_screening_tab_failed_load_clears_previous_field(app):
    """A download the library cannot screen shows the error in the status line
    and leaves nothing of the previous field behind."""
    from diive.gui.widgets.stepwise_method_params import ZScoreParams

    tab = _staged_meteo_tab(_meteo_download([("10min", "2D")]))
    _run_meteo_chain(tab, [ZScoreParams().step()])
    assert tab._payload is not None and tab.add_btn.isEnabled()

    # Too few records to screen: the library refuses to build the screening.
    bad = _meteo_download([("10min", "10min")])
    tab.load_staged({"data_detailed": {"TA_T1_2_1": bad}, "field": "TA_T1_2_1",
                     "utc_offset": 1})
    _wait_for_worker(tab)
    assert tab.status.text().startswith("Could not load TA_T1_2_1 for screening:")
    assert tab._mscr is None and tab._df is None and tab._var is None
    assert tab._payload is None and tab._result_df is None and tab._corrected is None
    assert tab.varpanel.list.count() == 0
    assert not tab.add_btn.isEnabled()
    assert tab.qcf_label.text() == "QCF: run to compute."
    assert tab.report_text.toPlainText() == ""
    assert [t.get_text() for a in tab.canvas.fig.axes for t in a.texts] == \
        ["Select a variable to screen."]
    tab._run()  # nothing to run, and no error
    assert tab._payload is None


def test_meteo_screening_tab_state_round_trip(app):
    """save_state / restore_state keep the chain and the measurement. The
    corrections rows are covered by test_meteo_screening_restores_saved_corrections."""
    from diive.gui.tabs.meteo_screening import MeteoScreeningTab
    from diive.gui.widgets.stepwise_method_params import AbsLimParams

    tab = _staged_meteo_tab(_meteo_download([("10min", "2D")]))
    tab._steps = [AbsLimParams().step()]
    row = tab.corrections_panel._rows["setto_min"]
    row.enable.setChecked(True)
    row.threshold.setValue(5.0)
    state = tab.save_state()

    fresh = MeteoScreeningTab()
    fresh.widget()
    fresh.restore_state(state)
    assert fresh._steps == tab._steps
    assert fresh.corrections_panel.measurement() == "TA"


def test_meteo_screening_copy_python_renders_the_library_script(app):
    """Copy Python renders a StepwiseMeteoScreeningDb script with the staged
    download, the chain, the corrections and the resample settings."""
    from diive.gui.widgets.stepwise_method_params import AbsLimParams

    tab = _staged_meteo_tab(_meteo_download([("10min", "2D")]))
    lim = AbsLimParams()
    lim.maxval.setValue(50.0)
    tab._steps = [lim.step()]
    row = tab.corrections_panel._rows["setto_max"]
    row.enable.setChecked(True)
    row.threshold.setValue(19.0)
    tab._freq.setCurrentText("1h")
    tab._agg.setCurrentText("mean")
    tab._mincounts.setValue(0.5)

    code = tab._code_provider()
    compile(code, "<copy-python>", "exec")
    assert "StepwiseOutlierDetection" not in code
    for needle in ("dv.qaqc.StepwiseMeteoScreeningDb(", "dbc.download(",
                   "bucket='ch-xyz_raw'", "measurements=['TA']", "fields=['TA_T1_2_1']",
                   # The records' END range; stop is excluded, so one step later.
                   "start='2021-07-01 00:10:00'", "stop='2021-07-03 00:10:00'",
                   "timezone_offset_to_utc_hours=1,", "data_version='raw'",
                   "site='CH-XYZ'", "site_lat=47.29", "site_lon=7.73", "utc_offset=1,",
                   "mscr.flag_outliers_abslim_test(", "maxval=50.0", "mscr.addflag()",
                   "mscr.finalize_outlier_detection()",
                   "{'key': 'setto_max', 'kwargs': {'threshold': 19.0}}",
                   "mscr.resample(to_freqstr='1h', agg='mean', mincounts_perc=0.5)"):
        assert needle in code, needle


def test_meteo_screening_follows_site_coordinates(app):
    """Coordinates edited in Project settings after the download apply to the
    next run and correction; results computed with the old ones are cleared.
    An edit that leaves the screening coordinates alone keeps the results."""
    from diive.gui import site
    from diive.gui.widgets.stepwise_method_params import ZScoreParams

    field = "TA_T1_2_1"
    tab = _staged_meteo_tab(_meteo_download([("10min", "2D")]))
    try:
        _run_meteo_chain(tab, [ZScoreParams().step()])
        assert tab._payload["mscr"].site_lat == 47.29

        # Name only: nothing the screening computed is stale.
        site.manager.update(name="renamed", latitude=47.29, longitude=7.73,
                            elevation=0.0, utc_offset=1)
        assert tab._payload is not None

        # The project's UTC offset: the screening keeps the offset the staged
        # data were downloaded in (UTC+01:00, L277), so the results stay, and
        # the status line says to send the field again.
        site.manager.update(name="X", latitude=47.29, longitude=7.73,
                            elevation=0.0, utc_offset=2)
        assert tab._coords()["utc_offset"] == 1
        assert tab._payload is not None
        assert "send the field again" in tab.status.text()
        site.manager.update(name="X", latitude=47.29, longitude=7.73,
                            elevation=0.0, utc_offset=1)
        _run_meteo_chain(tab, tab._steps)
        assert tab._payload["mscr"].utc_offset == 1

        site.manager.update(name="X", latitude=-33.9, longitude=18.4, elevation=0.0,
                            utc_offset=1)
        assert tab._payload is None and tab._result_df is None
        assert tab._chain_dirty and not tab.add_btn.isEnabled()
        assert tab.status.text().startswith("Site coordinates changed")

        _run_meteo_chain(tab, tab._steps)
        mscr = tab._payload["mscr"]
        assert (mscr.site_lat, mscr.site_lon, mscr.utc_offset) == (-33.9, 18.4, 1)
        assert mscr.outlier_detection[field].site_lat == -33.9
        assert "site_lat=-33.9" in tab._code_provider()

        # Corrections without a run use the new coordinates too.
        site.manager.update(name="X", latitude=46.0, longitude=8.0, elevation=0.0,
                            utc_offset=1)
        assert tab._payload is None
        row = tab.corrections_panel._rows["setto_max"]
        row.enable.setChecked(True)
        row.threshold.setValue(19.0)
        tab.run_corrections_btn.click()
        QApplication.processEvents()
        assert tab._corrected is not None and tab._corrected.max() == 19.0
        assert (tab._mscr_work.site_lat, tab._mscr_work.site_lon) == (46.0, 8.0)
    finally:
        site.manager.update(name="X", latitude=47.29, longitude=7.73, elevation=0.0,
                            utc_offset=1)


def test_meteo_screening_uses_project_utc_offset(app):
    """The staged data are screened in the UTC offset they were downloaded in
    (the Database explorer downloads in the project's offset), and Copy Python
    uses the same offset (L277). After the project's offset changes, or is no
    longer set, the status line says to send the field again. Without staged
    data the project's offset is used. A saved offset from an older project is
    ignored on restore."""
    from diive.gui import site
    from diive.gui.tabs.meteo_screening import MeteoScreeningTab
    from diive.gui.widgets.project_offset import NOT_SET_WARNING
    from diive.gui.widgets.stepwise_method_params import AbsLimParams

    changed = "UTC offset changed after the download"
    tab = _staged_meteo_tab(_meteo_download([("10min", "2D")]))
    try:
        assert NOT_SET_WARNING not in tab.status.text()
        _run_meteo_chain(tab, [AbsLimParams().step()])
        assert tab._payload["mscr"].utc_offset == 1
        assert "utc_offset=1," in tab._code_provider()

        state = tab.save_state()
        assert "utc_offset" not in state
        fresh = MeteoScreeningTab()
        fresh.widget()
        fresh.restore_state({**state, "utc_offset": 5})  # older project
        assert fresh._coords()["utc_offset"] == 1

        # The rule (L277): the staged timestamps are in the download's offset
        # (UTC+1), so the run and Copy Python both keep it after the project's
        # offset changed. Before, the run took the project's offset and the
        # script the download's, so the script did not reproduce the run.
        site.manager.update(name="X", latitude=47.29, longitude=7.73, elevation=0.0,
                            utc_offset=3)
        assert changed in tab.status.text()
        _run_meteo_chain(tab, tab._steps)
        assert tab._payload["mscr"].utc_offset == 1
        assert "utc_offset=1," in tab._code_provider()
        assert "utc_offset=3" not in tab._code_provider()
        assert changed in tab.status.text()

        site.manager.configured = False
        site.manager.changed.emit()
        _run_meteo_chain(tab, tab._steps)
        assert tab._payload["mscr"].utc_offset == 1
        assert changed in tab.status.text()
        assert "utc_offset=1," in tab._code_provider()
        # Data downloaded while the offset was not set are in UTC+00:00 (0 is
        # used and the status line warns).
        assert fresh._coords()["utc_offset"] == 0
        tab.load_staged({"data_detailed": {"TA_T1_2_1": _meteo_download([("10min", "2D")])},
                         "field": "TA_T1_2_1", "measurement": "TA",
                         "bucket": "ch-xyz_raw", "data_version": "raw", "utc_offset": 0})
        _wait_for_worker(tab)
        _run_meteo_chain(tab, [AbsLimParams().step()])
        assert tab._payload["mscr"].utc_offset == 0
        assert NOT_SET_WARNING in tab.status.text()
        assert changed not in tab.status.text()
    finally:
        site.manager.update(name="X", latitude=47.29, longitude=7.73, elevation=0.0,
                            utc_offset=1)


def test_database_explorer_downloads_in_project_utc_offset(app, monkeypatch):
    """The Database explorer shows the project's UTC offset read-only, seeds the
    pickers in it and passes it to the download and the screening hand-off.
    While it is not set, the note and the download status warn and 0 is used."""
    from diive.gui import db, site
    from diive.gui.tabs.database_explorer import DatabaseExplorerTab
    from diive.gui.widgets.project_offset import NOT_SET_WARNING, ProjectUtcOffset

    calls, handed = [], []
    frame = _meteo_download([("10min", "1D")])

    class _Backend:
        def download_detailed_chunked(self, *args):
            calls.append(args)
            return {"TA_T1_2_1": frame}

    def _download(tab):
        tab._on_download()
        status = tab._status.text()
        while tab._download_runner.is_running:
            QApplication.processEvents()
            time.sleep(0.005)
        QApplication.processEvents()
        return status

    site.manager.update(name="X", latitude=47.29, longitude=7.73, elevation=0.0,
                        utc_offset=1)
    monkeypatch.setattr(db.manager, "request_screening", handed.append)
    tab = DatabaseExplorerTab()
    tab.widget()
    try:
        assert isinstance(tab._utc_offset, ProjectUtcOffset)
        assert tab._utc_offset.text() == "UTC+01:00"
        assert tab._utc_offset.warning_mark.isHidden()
        assert "UTC+01:00" in tab._tz_note.text()
        tab._bucket, tab._measurement = "ch-xyz_raw", "TA"
        tab._field, tab._data_version = "TA_T1_2_1", "raw"
        tab._seed_download_range("2021-07-01 00:00:00", "2021-07-03 00:00:00")
        assert tab._start_edit.dateTime().toString("yyyy-MM-dd HH:mm:ss") == \
            "2021-07-01 01:00:00"                        # UTC shown in UTC+01:00
        monkeypatch.setattr(db.manager, "backend", _Backend())
        status = _download(tab)
        assert NOT_SET_WARNING not in status
        assert calls[-1][6] == 1                         # utc_offset
        tab._hand_off({"TA_T1_2_1": frame})
        assert handed[-1]["utc_offset"] == 1

        site.manager.configured = False
        site.manager.changed.emit()
        assert tab._utc_offset.text() == "not set"
        assert not tab._utc_offset.warning_mark.isHidden()
        assert tab._tz_note.text() == NOT_SET_WARNING
        assert tab._start_edit.dateTime().toString("yyyy-MM-dd HH:mm:ss") == \
            "2021-07-01 00:00:00"                        # re-seeded in UTC
        status = _download(tab)
        assert NOT_SET_WARNING in status
        assert calls[-1][6] == 0
    finally:
        site.manager.update(name="X", latitude=47.29, longitude=7.73, elevation=0.0,
                            utc_offset=1)


def _set_screening_corrections(panel):
    """Enable two corrections with non-default parameters on *panel* (TA or SW)."""
    rmax = panel._rows["setto_max"]
    rmax.enable.setChecked(True)
    rmax.threshold.setValue(19.0)
    rval = panel._rows["setto_value"]
    rval.enable.setChecked(True)
    rval.dates.setText("2021-07-01 06:00..2021-07-01 08:00")
    rval.value.setValue(-1.5)


def test_stepwise_screening_restores_saved_corrections(app):
    """Saved correction rows survive restore_state on a fresh tab, both before
    any data arrives and after a push that auto-detected another measurement
    (the project-open order). The panel's set_state used to switch the
    measurement after taking over the saved rows, and the rebuild overwrote
    them with the fresh panel's defaults."""
    import numpy as np
    from diive.gui import site
    from diive.gui.tabs.stepwise import StepwiseScreeningTab

    site.manager.update(name="X", latitude=47.29, longitude=7.73, elevation=0.0,
                        utc_offset=1)
    idx = pd.date_range("2021-07-01 00:30", periods=48 * 5, freq="30min",
                        name="TIMESTAMP_END")
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    ta = 15 + 5 * np.sin(2 * np.pi * (hour - 9) / 24)
    # First column is not TA: a fresh tab auto-selects it on the push.
    df = pd.DataFrame({"x": 1.0, "TA_T1_2_1": ta}, index=idx)

    tab = StepwiseScreeningTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("TA_T1_2_1")
    _set_screening_corrections(tab.corrections_panel)
    tab.run_corrections_btn.click()
    saved_corrs = tab.corrections_panel.corrections()
    assert [c["key"] for c in saved_corrs] == ["setto_max", "setto_value"]
    assert tab._corrected is not None and tab._corrected.max() == 19.0
    state = tab.save_state()

    # Direct restore, no data yet.
    fresh = StepwiseScreeningTab()
    fresh.widget()
    fresh.restore_state(state)
    assert fresh.corrections_panel.get_state() == state["corrections"]
    assert fresh.corrections_panel.corrections() == saved_corrs

    # Project-open order: data pushed first (measurement detected from "x").
    fresh = StepwiseScreeningTab()
    fresh.widget()
    fresh.on_data_loaded(df)
    assert fresh.corrections_panel.measurement() != "TA"
    fresh.restore_state(state)
    assert fresh.corrections_panel.measurement() == "TA"
    assert fresh.meas_combo.currentData() == "TA"
    assert fresh.corrections_panel.get_state() == state["corrections"]
    assert fresh.corrections_panel.corrections() == saved_corrs
    assert fresh._var == "TA_T1_2_1"
    pd.testing.assert_series_equal(fresh._corrected, tab._corrected)


def test_meteo_screening_restores_saved_corrections(app):
    """Saved correction rows survive restore_state on a fresh Meteo screening
    tab, and apply once the field is staged again."""
    from diive.gui.tabs.meteo_screening import MeteoScreeningTab

    frame = _meteo_download([("10min", "2D")])
    tab = _staged_meteo_tab(frame)
    _set_screening_corrections(tab.corrections_panel)
    tab.run_corrections_btn.click()
    QApplication.processEvents()
    saved_corrs = tab.corrections_panel.corrections()
    assert [c["key"] for c in saved_corrs] == ["setto_max", "setto_value"]
    assert tab._corrected is not None and tab._corrected.max() == 19.0
    state = tab.save_state()

    fresh = MeteoScreeningTab()
    fresh.widget()
    fresh.restore_state(state)
    assert fresh.corrections_panel.get_state() == state["corrections"]
    assert fresh.corrections_panel.corrections() == saved_corrs

    # The staged download is not part of the project; stage it again and run.
    fresh.on_data_loaded(pd.DataFrame(
        {"x": 1.0}, index=pd.date_range("2021-06-30 00:15", "2021-07-10 23:45",
                                        freq="30min", name="TIMESTAMP_MIDDLE")))
    fresh.load_staged({"data_detailed": {"TA_T1_2_1": frame}, "field": "TA_T1_2_1",
                       "measurement": "TA", "bucket": "ch-xyz_raw",
                       "data_version": "raw", "utc_offset": 1})
    _wait_for_worker(fresh)
    assert fresh.corrections_panel.corrections() == saved_corrs
    fresh.run_corrections_btn.click()
    QApplication.processEvents()
    pd.testing.assert_series_equal(fresh._corrected, tab._corrected)


def test_project_round_trip_keeps_screening_corrections(window, tmp_path):
    """A project saved with a Stepwise screening tab reopens with its
    correction rows and the corrected series, through MainWindow's open path."""
    window._open_menu_tab("Stepwise screening")
    tab = window._menu_tab_list[-1]
    tab._select("Tair_f")
    assert tab.corrections_panel.measurement() == "TA"
    panel = tab.corrections_panel
    rmax = panel._rows["setto_max"]
    rmax.enable.setChecked(True)
    rmax.threshold.setValue(19.0)
    rmiss = panel._rows["set_exact_to_missing"]
    rmiss.enable.setChecked(True)
    rmiss.values.setText("0, -9999")
    tab.run_corrections_btn.click()
    saved_state = panel.get_state()
    saved_corrs = panel.corrections()
    assert tab._corrected is not None and tab._corrected.max() == 19.0

    folder = tmp_path / "P.diive"
    assert window._write_project(folder, "P")
    assert window._load_project_folder(folder)
    QApplication.processEvents()

    restored = next(t for t in window._menu_tab_list
                    if t._menu_label == "Stepwise screening")
    assert restored is not tab
    assert restored.corrections_panel.get_state() == saved_state
    assert restored.corrections_panel.corrections() == saved_corrs
    assert restored._var == "Tair_f"
    pd.testing.assert_series_equal(restored._corrected, tab._corrected)


def test_abslim_step_in_the_picker(app):
    """Absolute limits is offered in the step picker; its per-period limits are
    seeded from the global ones and round-trip through the editor; it runs."""
    from diive.gui.tabs.stepwise import StepwiseScreeningTab
    from diive.gui.widgets.stepwise_cards import StepEditorDialog
    from diive.gui.widgets.stepwise_method_params import (
        STEP_METHOD_BY_KEY,
        AbsLimParams,
        method_labels,
    )

    assert ("flag_outliers_abslim_test", "Absolute limits") in method_labels()
    assert STEP_METHOD_BY_KEY["flag_outliers_abslim_test"] is AbsLimParams

    p = AbsLimParams()
    assert p.kwargs() == dict(minval=-10_000.0, maxval=10_000.0, separate_day_night=False)
    p.minval.setValue(-5.0)
    p.maxval.setValue(30.0)
    assert not p.min_dt.isEnabled()
    p.dn_cb.setChecked(True)  # seeds all four per-period limits
    assert (p.min_dt.value(), p.max_dt.value(), p.min_nt.value(), p.max_nt.value()) == \
        (-5.0, 30.0, -5.0, 30.0)
    p.max_nt.setValue(20.0)
    step = p.step()
    assert step["kwargs"]["maxval_nighttime"] == 20.0
    assert step["kwargs"]["separate_day_night"] is True

    dlg = StepEditorDialog(step=step)
    assert dlg.method.currentData() == "flag_outliers_abslim_test"
    assert dlg.step() == step
    dlg.deleteLater()

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-06-01", periods=48 * 5, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.0)
    df.index.name = "TIMESTAMP_END"
    df.loc[df.index[[10, 100]], "observed_value"] = 500.0
    tab = StepwiseScreeningTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("observed_value")
    glob = AbsLimParams()
    glob.maxval.setValue(100.0)
    tab._steps = [glob.step(), step]
    tab._worker(df, "observed_value", tab._steps, tab._coords(), True, tab._run_id)
    QApplication.processEvents()
    assert list(tab._payload["removed"][0]) == list(df.index[[10, 100]])
    assert len(tab._step_cards) == 2


def test_correction_tabs(app):
    # The standalone correction tabs (RF/XGB-style shared template): each is one
    # correction on a selected variable, producing a corrected column + provenance,
    # with a reproducible script. Available for any variable (no measurement lock).
    import diive as dv
    from diive.core.metadata import ATTRS_KEY
    from diive.gui.tabs.corrections_nighttime_offset import NighttimeZeroOffsetTab
    from diive.gui.tabs.corrections_setto_threshold import SetToMaxThresholdTab
    from diive.gui.tabs.corrections_set_missing import SetExactToMissingTab
    from diive.gui import site

    site.manager.update(author="t", description="", name="X", latitude=47.4,
                        longitude=8.5, elevation=500, utc_offset=1)

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-06-01", periods=48 * 10, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.0)
    df = df.rename(columns={"observed_value": "SW_IN_T1_2_1"})
    df.index.name = "TIMESTAMP_END"

    # --- Nighttime zero offset: needs coords (seeded from the site) ---
    tab = NighttimeZeroOffsetTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._select("SW_IN_T1_2_1")
    assert tab.needs_coords and tab.lat.value() == pytest.approx(47.4)

    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab._worker(df["SW_IN_T1_2_1"], tab._current_kwargs(),
                tab.lat.value(), tab.lon.value(), tab.utc.value())
    QApplication.processEvents()
    assert list(tab._result_df.columns) == ["SW_IN_T1_2_1_NIGHTOFFSET"]
    assert "SW_IN_T1_2_1_NIGHTOFFSET" in tab._result_df.attrs[ATTRS_KEY]
    assert tab.add_btn.isEnabled()
    # Diagnostics power the multi-panel preview + below-zero hero stats; after
    # the correction no records remain below zero (night forced to zero + clamp).
    e = tab._last_payload["extra"]
    assert {"offset", "corrected_by_offset", "n_below_zero_after",
            "n_below_zero_after_night"} <= e.keys()
    assert e["n_below_zero_after"] == 0
    assert e["n_below_zero_after_night"] == 0
    # clamp_negatives is on by default and omitted from the script; turning it off
    # surfaces in both the kwargs and the generated code.
    assert tab.clamp_cb.isChecked() and tab._current_kwargs() == {"clamp_negatives": True}
    assert "clamp_negatives" not in tab._python_code()
    tab.clamp_cb.setChecked(False)
    assert "clamp_negatives=False" in tab._python_code()
    tab.clamp_cb.setChecked(True)
    tab._add()
    QApplication.processEvents()
    assert "SW_IN_T1_2_1_NIGHTOFFSET" in emitted["df"].columns
    code = tab._python_code()
    compile(code, "<gen>", "exec")
    assert "remove_nighttime_zero_offset" in code  # general-purpose library fn

    # --- Set to max threshold: a generic, parameterized correction ---
    tmax = SetToMaxThresholdTab()
    tmax.widget()
    tmax.on_data_loaded(df)
    tmax._select("SW_IN_T1_2_1")
    tmax.threshold.setValue(5.0)
    tmax._worker(df["SW_IN_T1_2_1"], tmax._current_kwargs(), None, None, None)
    QApplication.processEvents()
    corrected = tmax._result_df["SW_IN_T1_2_1_SETMAX"]
    assert corrected.max() <= 5.0 + 1e-9            # capped
    assert "setto_threshold" in tmax._python_code()

    # --- Validation: set-exact-to-missing needs values before it runs ---
    miss = SetExactToMissingTab()
    miss.widget()
    miss.on_data_loaded(df)
    miss._select("SW_IN_T1_2_1")
    miss._run()                                      # no values entered
    assert miss._result_df is None
    assert "value" in miss.status.text().lower()


def _project_site(utc_offset: int | None):
    """Configure Project settings with *utc_offset*, or leave them unset (None)."""
    from diive.gui import site
    site.manager.update(author="t", description="", name="X", latitude=47.4,
                        longitude=8.5, elevation=500, utc_offset=utc_offset or 0)
    if utc_offset is None:
        site.manager.configured = False
        site.manager.changed.emit()


def test_correction_tab_uses_project_utc_offset(app):
    """The radiation correction shows the project's offset (read-only), passes it
    to the library and the script, stops saving it, and drops a pending result
    when the offset changes."""
    from diive.gui.tabs.corrections_nighttime_offset import NighttimeZeroOffsetTab
    from diive.gui.widgets.project_offset import ProjectUtcOffset

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-06-01", periods=48 * 5, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.0)
    df = df.rename(columns={"observed_value": "SW_IN_T1_2_1"})
    df.index.name = "TIMESTAMP_END"
    try:
        _project_site(2)
        tab = NighttimeZeroOffsetTab()
        tab.widget()
        tab.on_data_loaded(df)
        tab._select("SW_IN_T1_2_1")
        assert isinstance(tab.utc, ProjectUtcOffset)
        assert tab.utc.text() == "UTC+02:00" and not tab.utc.warning_mark.isVisibleTo(tab.utc)
        assert tab._coords()[2] == 2
        assert "utc_offset=2" in tab._python_code()
        state = tab.save_state()
        assert "utc" not in state["controls"]
        # An older project's saved offset is ignored.
        tab.restore_state({"var": "SW_IN_T1_2_1", "controls": {**state["controls"], "utc": 7}})
        assert tab._coords()[2] == 2

        tab._worker(df["SW_IN_T1_2_1"], tab._current_kwargs(), *tab._coords())
        QApplication.processEvents()
        assert tab._result_df is not None and tab.add_btn.isEnabled()
        _project_site(3)
        assert tab._result_df is None and not tab.add_btn.isEnabled()
        assert "UTC offset changed" in tab.status.text()

        _project_site(None)
        assert tab.utc.text() == "not set" and tab.utc.warning_mark.isVisibleTo(tab.utc)
        assert tab._coords()[2] == 0
    finally:
        _project_site(None)


def test_outlier_tabs_use_project_utc_offset(app):
    """Outlier tabs pass the project's offset to the detector and the script, warn
    when it is not set, and ignore an offset saved by an older project."""
    from diive.gui.tabs.outliers import HampelOutlierTab
    from diive.gui.tabs.outliers_trim import TrimLowOutlierTab
    from diive.gui.widgets.project_offset import NOT_SET_WARNING

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-06-01", periods=48 * 5, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.05)
    df.index.name = "TIMESTAMP_END"
    try:
        _project_site(2)
        tab = HampelOutlierTab()
        tab.widget()
        tab.on_data_loaded(df)
        tab._select("observed_value")
        tab.daynight_cb.setChecked(True)
        assert tab.utc.text() == "UTC+02:00"
        kwargs = tab._current_kwargs()
        assert kwargs["utc_offset"] == 2
        assert "utc_offset=2" in tab._python_code()
        state = tab.save_state()
        assert "utc" not in state["controls"]
        tab.restore_state({"var": "observed_value",
                           "controls": {**state["controls"], "utc": 7}})
        assert tab._current_kwargs()["utc_offset"] == 2

        # A pending result made with another offset is dropped on a change.
        tab._worker(df["observed_value"], kwargs, False, True)
        QApplication.processEvents()
        assert tab._result_df is not None
        _project_site(1)
        assert tab._result_df is None and not tab.add_btn.isEnabled()

        # Not set: the trim-low day/night split runs with 0 and warns.
        _project_site(None)
        trim = TrimLowOutlierTab()
        trim.widget()
        trim.on_data_loaded(df)
        trim._select("observed_value")
        trim.trim_daytime.setChecked(True)
        assert trim.trim_utc.text() == "not set"
        kw = trim._current_kwargs()
        assert kw["utc_offset"] == 0
        assert "trim_utc" not in trim.save_state()["controls"]
        trim._worker(df["observed_value"], kw, False)
        QApplication.processEvents()
        assert trim._result_df is not None
        assert NOT_SET_WARNING in trim.status.text()
    finally:
        _project_site(None)


def test_stepwise_screening_uses_project_utc_offset(app):
    """Stepwise screening screens and scripts with the project's offset, clears a
    result when the offset changes, and warns when it is not set."""
    from diive.gui.tabs.stepwise import StepwiseScreeningTab
    from diive.gui.widgets.project_offset import NOT_SET_WARNING
    from diive.gui.widgets.stepwise_method_params import ZScoreParams

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-06-01", periods=48 * 5, freq="30min", trend_slope=0.0,
        seasonal_strength=5, noise_level=1, outlier_fraction=0.05)
    df.index.name = "TIMESTAMP_END"
    try:
        _project_site(2)
        tab = StepwiseScreeningTab()
        tab.widget()
        tab.on_data_loaded(df)
        tab._select("observed_value")
        tab._steps = [ZScoreParams().step()]
        assert tab._coords()["utc_offset"] == 2
        assert "utc_offset=2" in tab._code_provider()
        tab._worker(df, "observed_value", tab._steps, tab._coords(), True, tab._run_id)
        QApplication.processEvents()
        assert tab._payload is not None
        assert NOT_SET_WARNING not in tab.status.text()

        _project_site(3)
        assert tab._payload is None and tab._chain_dirty
        assert "UTC offset" in tab.status.text()

        _project_site(None)
        tab._worker(df, "observed_value", tab._steps, tab._coords(), False, tab._run_id)
        QApplication.processEvents()
        assert tab._payload is not None
        assert NOT_SET_WARNING in tab.status.text()
    finally:
        _project_site(None)


def test_derived_variable_vpd_tab(app):
    # The derived-variable tabs (BaseDerivedVariableTab subclasses): one library
    # formula from a few existing columns, previewed and emitted as a DERIVED
    # column with a reproducible script. VPD is the first / reference subclass.
    from diive.core.metadata import ATTRS_KEY
    from diive.gui.tabs.derived_vpd import VpdFromTaRhTab

    idx = pd.date_range("2024-06-01", periods=48 * 10, freq="30min",
                        name="TIMESTAMP_END")
    df = pd.DataFrame(
        {"TA": 15.0 + 5.0 * pd.Series(range(len(idx)), index=idx).mod(48) / 48.0,
         "RH": 60.0 + pd.Series(range(len(idx)), index=idx).mod(30).astype(float)},
        index=idx)

    tab = VpdFromTaRhTab()
    tab.widget()
    tab.on_data_loaded(df)
    # Inputs auto-seed by name and preview immediately; but nothing is computed
    # until Calculate is pressed (Add stays disabled, result panel empty).
    assert tab.picker.picks() == {"ta": "TA", "rh": "RH"}
    assert tab._out_name() == "VPD_kPa"
    assert tab.varpanel.list.count() == 2               # the shared variable list
    assert tab._result is None and not tab.add_btn.isEnabled()

    tab._calculate()
    QApplication.processEvents()
    assert tab._result is not None and tab._result.name == "VPD_kPa"
    # VPD matches the library function exactly (the tab only wires it up).
    expected = dv.variables.calc_vpd_from_ta_rh(df, rh_col="RH", ta_col="TA")
    pd.testing.assert_series_equal(
        tab._result, expected.rename("VPD_kPa"), check_names=True)
    assert tab.add_btn.isEnabled()

    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab._add()
    QApplication.processEvents()
    assert list(emitted["df"].columns) == ["VPD_kPa"]
    prov = emitted["df"].attrs[ATTRS_KEY]["VPD_kPa"]
    assert prov["origin"] == "derived" and "vpd" in prov["tags"]

    # Copy Python reproduces the calculation and compiles.
    code = tab._python_code()
    compile(code, "<gen>", "exec")
    assert "calc_vpd_from_ta_rh" in code and "VPD_kPa" in code

    # Dragging a variable onto a field is a plain-text drop onto a DropComboBox;
    # simulate the effect (setCurrentText) — it stales the result until the next
    # Calculate and refreshes that input's preview.
    tab.picker.combos()["ta"].setCurrentText("RH")      # valid column, recomputes previews
    QApplication.processEvents()
    assert tab._result is None and not tab.add_btn.isEnabled()

    # A pick that isn't a real column (e.g. a stale restored selection) makes
    # Calculate + Copy Python no-ops.
    combo = tab.picker.combos()["rh"]
    combo.addItem("NOT_A_COLUMN")
    combo.setCurrentText("NOT_A_COLUMN")
    QApplication.processEvents()
    tab._calculate()
    assert tab._result is None and not tab.add_btn.isEnabled()
    assert tab._python_code() is None


def test_derived_variable_potrad_tab(app):
    # The coords-only derived-variable tab: no input columns at all, so the base
    # hides the variable list + input box and the site coordinates are the input.
    from diive.core.metadata import ATTRS_KEY
    from diive.gui.tabs.derived_potrad import PotradTab
    from diive.gui import site

    idx = pd.date_range("2024-06-01", periods=48 * 10, freq="30min",
                        name="TIMESTAMP_MIDDLE")
    df = pd.DataFrame({"TA": 15.0}, index=idx)

    tab = PotradTab()
    tab.widget()
    tab.on_data_loaded(df)
    assert tab.picker.picks() == {}                     # no input columns
    assert tab.varpanel is None                         # no list to drag from
    assert not tab.picker.isVisible()                   # empty box stays hidden
    assert tab._out_name() == "SW_IN_POT"
    assert tab._result is None and not tab.add_btn.isEnabled()

    # Without configured coordinates the result would silently be the (0, 0) at
    # UTC curve, so Calculate refuses instead of emitting it.
    site.manager.configured = False
    tab._calculate()
    QApplication.processEvents()
    assert tab._result is None and not tab.add_btn.isEnabled()
    assert "coordinates" in tab.status.text().lower()

    site.manager.update(author="t", description="", name="X", latitude=46.8,
                        longitude=9.8559, elevation=500, utc_offset=1)
    assert tab.lat.value() == pytest.approx(46.8)       # seeded from the site
    tab._calculate()
    QApplication.processEvents()
    assert tab._result is not None and tab._result.name == "SW_IN_POT"
    # Matches the library function exactly (the tab only wires it up).
    expected = dv.variables.potrad(df.index, lat=46.8, lon=9.8559, utc_offset=1)
    pd.testing.assert_series_equal(tab._result, expected, check_names=True)
    assert tab.add_btn.isEnabled()

    # With no input panels to share the space, the result gets three views: the
    # per-month diel cycles over the full time series, and the heatmap on the
    # right spanning both rows (plus the heatmap's colorbar axes).
    fig = tab._result_panel.canvas.fig
    titled = {ax.get_title(): ax.get_position() for ax in fig.axes if ax.get_title()}
    assert set(titled) == {"Diel cycle per month", "Full time series",
                           "SW_IN_POT (30min)"}
    diel, ts, heat = (titled["Diel cycle per month"], titled["Full time series"],
                      titled["SW_IN_POT (30min)"])
    assert diel.y0 > ts.y1                     # diel cycles stacked above the series
    assert heat.x0 > diel.x1 and heat.x0 > ts.x1   # heatmap is right of both
    assert heat.y0 <= ts.y0 and heat.y1 >= diel.y1  # ... and spans both rows

    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab._add()
    QApplication.processEvents()
    assert list(emitted["df"].columns) == ["SW_IN_POT"]
    prov = emitted["df"].attrs[ATTRS_KEY]["SW_IN_POT"]
    # No input columns, so the derived column has no parent to inherit from.
    assert prov["origin"] == "derived" and prov["parent"] is None
    assert "radiation" in prov["tags"]

    # Copy Python reproduces the calculation and compiles.
    code = tab._python_code()
    compile(code, "<gen>", "exec")
    assert "potrad" in code and "46.8" in code
    # The library already names the result SW_IN_POT — no redundant rename.
    assert "rename" not in code
    tab.name_edit.setText("SW_IN_POT_calc")
    assert "rename('SW_IN_POT_calc')" in tab._python_code()


def test_flux_chain_tab_level33_detection(app, configured_site):
    # L3.3 supports detecting the USTAR threshold (ONEFlux / REddyProc bootstrap)
    # as an alternative to constant thresholds. The detected CUT percentiles
    # become USTAR scenarios; Copy Python renders run_level33_ustar_detection.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN()
    ta = [c for c in df.columns if c.upper().startswith("TA_")][0]
    sw = [c for c in df.columns if c.upper().startswith("SW_IN") and "POT" not in c.upper()][0]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)
    # TA must not auto-pick a USTAR column ("TA" is a substring of "USTAR").
    assert "USTAR" not in tab.l33_ta.currentText().upper()

    tab.l33_enable.setChecked(True)
    tab.l33_mode.setCurrentIndex(1)  # detect
    tab.l33_ta.setCurrentText(ta)
    tab.l33_swin.setCurrentText(sw)
    tab._steps = [HampelParams().step()]

    # Default method: ONEFlux moving point + change point, iterations = default.
    assert tab.l33_method.currentData() == "oneflux"
    assert tab.l33_niter.value() == 0 and tab.l33_niter.specialValueText()
    kw = tab._level33_kwargs()
    assert kw["n_iter"] is None
    tab.l33_niter.setValue(15)
    kw = tab._level33_kwargs()
    assert kw and kw.get("_detection") is True
    assert kw["ta_col"] == ta and kw["swin_col"] == sw
    assert kw["detection_mode"] == "oneflux" and kw["n_iter"] == 15
    assert "detector_kwargs" not in kw and "detection_kwargs" not in kw

    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "run_level33_ustar_detection(" in code
    assert "run_level33_constant_ustar(" not in code
    assert "detector_" not in code
    assert "detection_mode=" not in code  # the default is left out

    # The moving point stratification goes to mp_kwargs, only where MP runs.
    tab.l33_ta_classes.setValue(6)
    kw = tab._level33_kwargs()
    assert kw["detection_kwargs"] == {"mp_kwargs": {"ta_classes_count": 6}}
    assert "detection_kwargs={'mp_kwargs': {'ta_classes_count': 6}}" in tab._code()
    tab.l33_method.setCurrentIndex(tab.l33_method.findData("oneflux_cp"))
    assert not tab.l33_ta_classes.isEnabled()
    kw = tab._level33_kwargs()
    assert kw["detection_mode"] == "oneflux_cp" and "detection_kwargs" not in kw
    assert "detection_mode='oneflux_cp'" in tab._code()
    tab.l33_method.setCurrentIndex(tab.l33_method.findData("oneflux_mp"))
    assert tab.l33_ta_classes.isEnabled()
    tab.l33_ta_classes.setValue(7)
    kw = tab._level33_kwargs()

    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, kw)
    assert "CUT_50" in data.levels.filteredseries_level33_qcf
    det = getattr(data.levels, "ustar_detection", None)
    assert det is not None and det.mode == "oneflux_mp" and det.n_iter == 15
    tab._on_done(data)
    QApplication.processEvents()
    assert "Detected CUT (ONEFlux MP)" in tab.summary.toPlainText()

    # Mode and method round-trip through save/restore.
    state = tab.save_state()
    assert state["controls"]["l33_method"] == "oneflux_mp"
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2.l33_mode.currentIndex() == 1
    assert tab2.l33_ta.currentText() == ta
    assert tab2.l33_method.currentData() == "oneflux_mp"


def test_flux_chain_tab_level33_old_state(app):
    # Projects saved before the u* method choice ran the moving point bootstrap
    # and stored the old mode label. They restore to detection with ONEFlux MP.
    from diive.gui.tabs.fluxchain import FluxChainTab
    tab = FluxChainTab(); tab.widget()
    tab.restore_state({"controls": {"l33_mode": "Detect (moving point, Papale 2006)",
                                    "l33_niter": 100, "l33_ta_classes": 6},
                       "l33_enabled": True})
    assert tab.l33_mode.currentIndex() == 1
    assert tab.l33_method.currentData() == "oneflux_mp"
    assert tab.l33_niter.value() == 100 and tab.l33_ta_classes.value() == 6
    assert not tab.l33_night.isChecked()
    # A fresh tab restored from an empty state keeps the defaults.
    tab2 = FluxChainTab(); tab2.widget(); tab2.restore_state({})
    assert tab2.l33_method.currentData() == "oneflux"


def test_flux_chain_tab_level33_nighttime_only(app, configured_site):
    # "Filter nighttime only" works for constant thresholds (needs an SW_IN pick)
    # and detection, reaches the library as nighttime_only/swin_col, and keeps
    # daytime records that the day-and-night filter removes.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]
    sw = [c for c in df.columns if c.upper().startswith("SW_IN") and "POT" not in c.upper()][0]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.3, "CUT_50")]
    tab._steps = [HampelParams().step()]
    assert not tab.l33_night.isChecked()
    assert "nighttime_only" not in tab._level33_kwargs()
    # SW_IN shows only when needed (constant mode, day and night: hidden).
    assert not tab._l33_modeform.isRowVisible(tab.l33_swin)
    base = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, tab._level33_kwargs())

    tab.l33_night.setChecked(True)
    assert tab._l33_modeform.isRowVisible(tab.l33_swin)
    tab.l33_swin.setCurrentText(sw)
    kw = tab._level33_kwargs()
    assert kw["nighttime_only"] is True and kw["swin_col"] == sw
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "nighttime_only=True" in code and f"swin_col={sw!r}" in code
    night = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                         tab._level31_kwargs(), tab._steps, kw)
    n_base = int(base.levels.filteredseries_level33_qcf["CUT_50"].count())
    n_night = int(night.levels.filteredseries_level33_qcf["CUT_50"].count())
    assert n_night > n_base  # daytime low-USTAR records are kept

    # No SW_IN column: constant night-only filtering is incomplete.
    tab.l33_swin.setCurrentIndex(-1)
    assert tab._level33_kwargs() is None

    # Detection passes the flag on as well.
    tab.l33_swin.setCurrentText(sw)
    tab.l33_mode.setCurrentIndex(1)
    kw = tab._level33_kwargs()
    assert kw["_detection"] and kw["nighttime_only"] is True and kw["swin_col"] == sw
    assert "nighttime_only=True" in tab._code()

    # The checkbox round-trips through save/restore.
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(tab.save_state())
    assert tab2.l33_night.isChecked()


def test_level33_codegen_replaces_deprecated_detector_args(app):
    # Old specs with detector_kwargs render in the replacement form, never with
    # the deprecated arguments.
    from diive.flux.postprocessingchain import level33_to_code
    spec = {"_detection": True, "ta_col": "TA", "swin_col": "SW_IN",
            "detector_kwargs": {"ta_classes_count": 6}}
    code = level33_to_code({"fluxcol": "FC"}, {}, {}, [], spec)
    compile(code, "<gen>", "exec")
    assert "detector_" not in code
    assert "detection_mode='oneflux_mp'" in code
    assert "detection_kwargs={'mp_kwargs': {'ta_classes_count': 6}}" in code
    spec = {"_detection": True, "ta_col": "TA", "swin_col": "SW_IN",
            "detection_mode": "reddyproc", "nighttime_only": True}
    code = level33_to_code({"fluxcol": "FC"}, {}, {}, [], spec)
    assert "detection_mode='reddyproc'" in code and "nighttime_only=True" in code


def test_flux_chain_tab_level33_vut(app, configured_site):
    # L3.3 detection can apply per-year VUT thresholds instead of a constant CUT.
    # CUT and VUT are mutually exclusive strategies.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN()
    ta = [c for c in df.columns if c.upper().startswith("TA_")][0]
    sw = [c for c in df.columns if c.upper().startswith("SW_IN") and "POT" not in c.upper()][0]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab.l33_enable.setChecked(True)
    tab.l33_mode.setCurrentIndex(1)   # detect
    tab.l33_apply.setCurrentIndex(1)  # VUT (per-year)
    tab.l33_method.setCurrentIndex(tab.l33_method.findData("oneflux_mp"))
    tab.l33_ta.setCurrentText(ta)
    tab.l33_swin.setCurrentText(sw)
    tab.l33_niter.setValue(10)
    tab._steps = [HampelParams().step()]

    kw = tab._level33_kwargs()
    assert kw.get("mode") == "vut"
    # The per-level path takes the same kwargs as run-all.
    assert tab._level_plan(4)["kwargs"]["mode"] == "vut"
    assert tab._stage_statuses()[4] == ("detect VUT · 3", "set")
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "mode='vut'" in code

    # Run-all (the synchronous core of the worker thread).
    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, kw)
    scen = list(data.levels.filteredseries_level33_qcf)
    assert scen == ["VUT_16", "VUT_50", "VUT_84"]
    assert data.levels.ustar_scenarios.threshold_type == "vut"
    tab._on_done(data)
    QApplication.processEvents()
    assert "Detected VUT (ONEFlux MP): VUT_16=" in tab.summary.toPlainText()

    # The VUT choice round-trips, also from the older item text.
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._level33_kwargs()["mode"] == "vut"
    tab3 = FluxChainTab(); tab3.widget()
    tab3.restore_state({"controls": {"l33_apply": "VUT (per-year)"}})
    assert tab3.l33_apply.currentIndex() == 1


def test_flux_chain_tab_level33_given_thresholds(app, configured_site):
    # Given thresholds are entered per percentile and run through
    # run_level33_ustar_detection(thresholds={...}): labels CUT_16/50/84, the
    # same flags as the constant thresholds with these labels.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.flux.postprocessingchain import run_level33_constant_ustar
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    assert tab.l33_mode.currentText() == "Given thresholds"
    for p, v in ((16, 0.18), (50, 0.30), (84, 0.27)):
        tab.l33_pct.setValue(p)
        tab.l33_value.setValue(v)
        tab._add_ustar()
    tab.l33_pct.setValue(50)        # a percentile again replaces its value
    tab.l33_value.setValue(0.22)
    tab._add_ustar()
    assert tab._ustar == [(0.18, "CUT_16"), (0.22, "CUT_50"), (0.27, "CUT_84")]
    assert tab.l33_list.count() == 3 and tab.l33_list.item(0).text().startswith("CUT_16")
    assert not tab.l33_legacy_note.isVisibleTo(tab._l33_constant_box)
    kw = tab._level33_kwargs()
    assert kw == {"_detection": True, "thresholds": {16: 0.18, 50: 0.22, 84: 0.27}}
    assert tab._stage_statuses()[4] == ("3 scenarios", "set")
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "run_level33_ustar_detection(" in code
    assert "thresholds={16: 0.18, 50: 0.22, 84: 0.27}" in code
    assert "run_level33_constant_ustar" not in code

    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, kw)
    assert list(data.levels.level33_qcf) == ["CUT_16", "CUT_50", "CUT_84"]
    assert data.levels.ustar_scenarios.source == "given"
    l32 = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                       tab._level31_kwargs(), tab._steps)
    const = run_level33_constant_ustar(
        l32, thresholds=[0.18, 0.22, 0.27], threshold_labels=["CUT_16", "CUT_50", "CUT_84"],
        showplot=False, verbose=False)
    pd.testing.assert_frame_equal(data.fpc_df, const.fpc_df)
    tab._on_done(data)
    QApplication.processEvents()
    assert "Given CUT: CUT_16=0.180  CUT_50=0.220  CUT_84=0.270" in tab.summary.toPlainText()

    # Saved state round trip: same [value, label] pairs as before.
    state = tab.save_state()
    assert state["l33_ustar"] == [[0.18, "CUT_16"], [0.22, "CUT_50"], [0.27, "CUT_84"]]
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._level33_kwargs() == kw


def test_flux_chain_tab_level33_old_constant_state(app, configured_site):
    # Projects saved before the percentile form: thresholds labelled by
    # percentile restore to it, free labels (CUT_NONE for H / LE, or none)
    # still run as constant thresholds with these labels.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]
    steps = [HampelParams().step()]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab.restore_state({"controls": {"l33_mode": "Constant thresholds"},
                       "l33_enabled": True, "l32_steps": steps,
                       "l33_ustar": [[0.1, "CUT_50"], [0.2, "CUT_0125"]]})
    assert tab.l33_mode.currentIndex() == 0
    assert tab._level33_kwargs() == {"_detection": True,
                                     "thresholds": {50: 0.1, 1.25: 0.2}}

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab.restore_state({"controls": {"l33_mode": "Constant thresholds"},
                       "l33_enabled": True, "l32_steps": steps,
                       "l33_ustar": [[0.0, "CUT_NONE"]]})
    assert tab.l33_legacy_note.isVisibleTo(tab._l33_constant_box)
    assert "CUT_NONE" in tab.l33_list.item(0).text()
    kw = tab._level33_kwargs()
    assert kw == {"thresholds": [0.0], "threshold_labels": ["CUT_NONE"]}
    assert "run_level33_constant_ustar(" in tab._code()
    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, kw)
    assert list(data.levels.level33_qcf) == ["CUT_NONE"]
    # REF needs thresholds by percentile: refused with a message.
    tab.l33_ref.setChecked(True)
    assert tab._level33_kwargs() is None
    assert tab._level_plan(4) is None
    assert "REF needs thresholds by percentile" in tab.summary.toPlainText()


def test_flux_chain_tab_level33_reference(app, configured_site):
    # "Add REF (ONEFlux)": L3.3 adds the 40 REF scenarios. L4.1 runs MDS on all,
    # run_level41_ustar_reference adds CUT_REF, then RF runs on the main
    # scenarios and the REF scenario only (finding L390).
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]
    ta = [c for c in df.columns if c.upper().startswith("TA_")][0]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    for p, v in [(16, 0.10), (50, 0.15), (84, 0.20)] + [
            (p, 0.05 + 0.002 * p) for p in ONEFLUX_REF_PERCENTILES]:
        tab.l33_pct.setValue(p)
        tab.l33_value.setValue(v)
        tab._add_ustar()
    assert len(tab._ustar) == 43 and tab._ustar[3][1] == "CUT_0125"
    tab.l41_rf.setChecked(True)
    tab.rf_n_est.setValue(3)        # keep the RF run fast
    tab.l41_mds.setChecked(True)
    tab.mds_ta.setCurrentText(ta)
    tab.l41_features.set_selected([ta])

    def run(idx):
        plan = tab._level_plan(idx)
        assert plan is not None, tab.summary.toPlainText()
        tab._level_worker(plan, tab._data, tab._df)
        QApplication.processEvents()

    for idx in range(5):            # through L3.3, without REF
        run(idx)
    assert len(tab._data.levels.level33_qcf) == 43
    assert tab._level41_methods() == ["mds", "rf"]

    # REF on: rf stays on, MDS is required.
    tab.l33_ref.setChecked(True)
    assert tab.l41_rf.isEnabled() and tab._level41_methods() == ["mds", "rf"]
    assert tab.l41_ref_note.isVisibleTo(tab._pages.widget(5))
    assert "REF scenario" in tab.l41_ref_note.text()
    assert tab._stage_statuses()[4] == ("43 scenarios + REF", "set")
    tab.l41_mds.setChecked(False)
    assert tab._level_plan(5) is None
    assert "needs MDS" in tab.summary.toPlainText()
    tab.l41_mds.setChecked(True)
    # L3.3 ran without REF: the REF selection is refused up front.
    assert tab._level_plan(5) is None
    assert "Run Level 3.3 again" in tab.summary.toPlainText()

    kw, cfg = tab._level33_kwargs(), tab._level41_cfg()
    assert kw["reference"] is True and cfg["ustar_reference"] is True
    assert cfg["methods"] == ["mds", "rf"]
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "reference=True" in code
    # Order: MDS -> REF -> RF, so RF includes the REF scenario.
    order = [code.index(s) for s in ("data = run_level41_mds(",
                                     "data = run_level41_ustar_reference(data)",
                                     "engineer = make_level41_engineer(",
                                     "data = run_level41_rf(")]
    assert order == sorted(order)

    run(4)                          # L3.3 with the 40 REF scenarios
    rec = tab._data.levels.ustar_scenarios
    assert len(rec.reference_labels) == 40 and "REF versions" in tab.summary.toPlainText()
    run(5)                          # MDS + REF + RF
    data = tab._data
    ref = data.levels.ustar_reference
    assert ref.label == "CUT_REF" and ref.scenario in rec.reference_labels
    assert ref.percentile in ONEFLUX_REF_PERCENTILES
    assert ref.gapfilled_col in data.fpc_df.columns and "CUT_REF" in ref.gapfilled_col
    # RF: the main scenarios and the REF scenario, not the other REF versions.
    assert sorted(data.gapfilled_cols()["rf"]) == sorted(
        ["CUT_16", "CUT_50", "CUT_84", ref.scenario])
    assert len(data.gapfilled_cols()["mds"]) == 43
    text = tab.summary.toPlainText()
    assert f"CUT_REF = {ref.scenario} (percentile {ref.percentile:g}" in text
    assert "REF per time resolution: HH" in text
    assert "REF u* percentile" in tab.report.toPlainText()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]

    # The REF series reaches the dataset with the other gap-filled outputs.
    tab._add_level(5)
    QApplication.processEvents()
    assert ref.gapfilled_col in emitted["df"].columns
    assert ref.flag_col in emitted["df"].columns

    # Saved state round trip: REF on, rf ticked.
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2.l33_ref.isChecked() and tab2._level33_kwargs()["reference"] is True
    assert tab2._level41_methods() == ["mds", "rf"]
    assert tab2._level41_cfg()["ustar_reference"] is True


def test_flux_chain_tab_level42_controls(app, configured_site):
    # L4.2 partitioning: the driver rows follow method and mode, the config
    # holds only what the variant needs, and Copy Python renders
    # run_level42_partitioning. Run-all refuses the nighttime method without
    # its L4.1 gap-filled NEE.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.partitioning_mode import set_combo_value
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    assert tab._stage_statuses()[6] == ("off", "off")
    assert tab._level42_cfg() is None
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)
    tab.l42_enable.setChecked(True)
    assert tab._l42_box.isVisibleTo(tab._pages.widget(6))
    assert "4.2" in tab.run_btn.text()
    # Nighttime diive (default): measured TA / SW_IN, gap-filled TA, L4.1 NEE.
    cfg = tab._level42_cfg()
    assert cfg == {"method": "nighttime", "mode": "diive", "ta": "TA_T1_47_1_gfXG",
                   "sw_in": "SW_IN_T1_47_1_gfXG", "ta_f": "TA_T1_47_1_gfXG",
                   "gapfill_method": "mds"}
    assert tab._stage_statuses()[6] == ("NT · diive", "set")
    assert tab._l42_form.isRowVisible(tab.l42_gapfill)
    assert not tab._l42_form.isRowVisible(tab._l42_cols["vpd_f"])
    # Daytime REddyProc: gap-filled drivers only, no L4.1 NEE.
    set_combo_value(tab.l42_method, "daytime")
    set_combo_value(tab.l42_mode, "reddyproc")
    cfg = tab._level42_cfg()
    assert set(cfg) == {"method", "mode", "ta_f", "sw_in_f", "vpd_f"}
    assert not tab._l42_form.isRowVisible(tab.l42_gapfill)
    assert not tab._l42_form.isRowVisible(tab._l42_cols["ta"])
    assert tab._l42_form.isRowVisible(tab._l42_cols["vpd_f"])
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "data = run_level42_partitioning(" in code
    assert "method='daytime'" in code and "mode='reddyproc'" in code
    assert "vpd_f='VPD_T1_47_1_gfXG'" in code
    assert "run_level42_ustar_reference" not in code

    # Without the NEE REF the GPP / RECO REF stays off, also when ticked.
    assert not tab.l42_ref.isEnabled()
    tab.l42_ref.setChecked(True)
    assert "ustar_reference" not in tab._level42_cfg()
    assert "Needs the NEE REF" in tab.l42_ref_note.text()

    # Nighttime with the gap-filled NEE of a method that does not run.
    set_combo_value(tab.l42_method, "nighttime")
    set_combo_value(tab.l42_mode, "oneflux")
    tab.l42_gapfill.setCurrentText("rf")
    tab._run()
    assert "needs the gap-filled NEE of Level 4.1 method 'rf'" in tab.summary.toPlainText()
    assert not tab._running

    # Saved state round trip (method / mode as values, drivers, REF tick).
    set_combo_value(tab.l42_method, "daytime")
    state = tab.save_state()
    assert state["controls"]["l42_method"] == "daytime"
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2.l42_enable.isChecked() and tab2.l42_ref.isChecked()
    assert tab2._level42_cfg() == tab._level42_cfg()


def test_flux_chain_tab_level42_diive_mode(app, configured_site):
    # Mode diive: the inputs of the same method in ONEFlux mode, its own
    # variant (dt_dv) and stage label, and Copy Python with mode='diive'.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.partitioning_mode import set_combo_value
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)
    tab.l42_enable.setChecked(True)
    set_combo_value(tab.l42_method, "daytime")
    set_combo_value(tab.l42_mode, "diive")
    assert set(tab._level42_cfg()) == {"method", "mode", "ta", "sw_in", "ta_f",
                                       "sw_in_f", "vpd_f", "gapfill_method"}
    assert tab._l42_variant() == "dt_dv"
    assert tab._stage_statuses()[6] == ("DT · diive", "set")
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "method='daytime'" in code and "mode='diive'" in code


def test_flux_chain_tab_level42_reference(app, configured_site):
    # L4.2 with the GPP / RECO REF: the option enables with the NEE REF, the
    # run adds GPP_DT_OF_CUT_REF / RECO_DT_OF_CUT_REF next to the partitioning
    # columns (daytime ONEFlux: the nighttime method leaves one month
    # unpartitioned), the REF percentiles per time resolution are shown, the columns
    # reach the dataset and Copy Python renders run_level42_ustar_reference.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.partitioning_mode import set_combo_value
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
    from diive.flux.postprocessingchain import ustar_scenario_labels
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    pcts = [50] + list(ONEFLUX_REF_PERCENTILES)
    tab._ustar = list(zip([0.15] + [0.05 + 0.002 * p for p in ONEFLUX_REF_PERCENTILES],
                          ustar_scenario_labels("CUT", pcts), strict=True))
    tab.l42_enable.setChecked(True)
    set_combo_value(tab.l42_method, "daytime")
    set_combo_value(tab.l42_mode, "oneflux")
    tab.l42_ref.setChecked(True)
    assert not tab.l42_ref.isEnabled()
    tab.l33_ref.setChecked(True)
    assert not tab.l42_ref.isEnabled()      # MDS not ticked yet
    tab.l41_mds.setChecked(True)
    assert tab.l42_ref.isEnabled()
    assert "GPP_DT_OF_CUT_REF" in tab.l42_ref_note.text()
    cfg = tab._level42_cfg()
    assert cfg["ustar_reference"] is True
    assert tab._stage_statuses()[6] == ("DT · ONEFlux + REF", "set")
    code = tab._code()
    compile(code, "<gen>", "exec")
    order = [code.index(s) for s in ("data = run_level41_ustar_reference(data)",
                                     "data = run_level42_partitioning(",
                                     "data = run_level42_ustar_reference(")]
    assert order == sorted(order)

    def run(idx):
        plan = tab._level_plan(idx)
        assert plan is not None, tab.summary.toPlainText()
        tab._level_worker(plan, tab._level_base(idx), tab._df)
        QApplication.processEvents()
        assert "Failed" not in tab.summary.toPlainText(), tab.summary.toPlainText()

    for idx in range(6):            # through L4.1 with the NEE REF
        run(idx)
    assert tab._data.levels.ustar_reference is not None
    l41_data = tab._data
    run(6)
    data = tab._data
    assert tab._reached == 6 and tab.rail._cards[6]._reached
    rec = data.levels.partitioning_reference["dt_of"]
    assert rec.columns == {"GPP": "GPP_DT_OF_CUT_REF", "RECO": "RECO_DT_OF_CUT_REF"}
    for col in rec.columns.values():
        assert data.fpc_df[col].notna().sum() > 0
    assert "GPP_DT_OF_CUT_50" in data.fpc_df.columns
    text = tab.summary.toPlainText()
    assert "Level 4.2 done: partitioning DT_OF" in text
    p = rec.results["GPP"].percentile["HH"]
    assert f"GPP_DT_OF_CUT_REF: REF u* percentile per time resolution: HH {p:g}" in text
    assert "REF u* percentile (ONEFlux ure" in tab.report.toPlainText()
    assert len(tab.canvas.fig.axes) == 2 and tab.canvas.fig.axes[0].lines
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]

    # The REF columns reach the dataset with the partitioning columns.
    assert tab._level_add_btns[6].isEnabled()
    tab._add_level(6)
    QApplication.processEvents()
    for col in ("GPP_DT_OF_CUT_REF", "RECO_DT_OF_CUT_REF", "GPP_DT_OF_CUT_50"):
        assert col in emitted["df"].columns

    # Re-running L4.1 starts from the container L4.2 started from.
    base = tab._level_base(5)
    assert base is l41_data and not base.levels.has_level42()


def test_flux_chain_tab_level42_failed_run_all_keeps_l41_base(app, configured_site):
    # L416: a run-all through L4.2 hands its L4.1 container to the GUI thread
    # with the result. A run-all that then fails leaves the tab as it was, so a
    # later L4.1 re-run still starts without the old L4.2.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)
    tab.l42_enable.setChecked(True)   # nighttime ONEFlux, gap-filled NEE from mds

    def run_all():
        tab._run()
        deadline = time.monotonic() + 300
        while tab._running:
            assert time.monotonic() < deadline, "run-all still running"
            QApplication.processEvents()
            time.sleep(0.005)
        QApplication.processEvents()

    run_all()
    assert tab._reached == 6, tab.summary.toPlainText()
    data, l41_data = tab._data, tab._l41_data
    assert data.levels.has_level42()
    assert l41_data is not None and not l41_data.levels.has_level42()
    assert l41_data.gapfilled_cols()

    def boom(*args, **kwargs):
        raise RuntimeError("simulated failure")
    tab._compute = boom
    run_all()
    assert tab.summary.toPlainText().startswith("Failed:")
    assert tab._data is data and tab._reached == 6
    assert tab._l41_data is l41_data
    base = tab._level_base(5)
    assert base is l41_data and not base.levels.has_level42()


def test_flux_chain_tab_level42_ref_needs_mds_nee(app, monkeypatch, configured_site):
    # L417: the GPP / RECO REF needs the gap-filled NEE from MDS where the
    # variant reads one (only MDS fills the 40 REF versions). The option
    # follows "Gap-filled NEE from", and the note says why it is off. The REF
    # step runs with warnings on.
    import diive.gui.tabs.fluxchain as mod
    from diive.gui.widgets.partitioning_mode import set_combo_value
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = mod.FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab.l33_enable.setChecked(True)
    tab.l33_ref.setChecked(True)
    tab.l41_mds.setChecked(True)
    tab.l41_rf.setChecked(True)
    tab.l42_enable.setChecked(True)
    tab.l42_ref.setChecked(True)
    for method, mode in (("nighttime", "oneflux"), ("nighttime", "reddyproc"),
                         ("daytime", "oneflux")):
        set_combo_value(tab.l42_method, method)
        set_combo_value(tab.l42_mode, mode)
        tab.l42_gapfill.setCurrentText("mds")
        assert tab.l42_ref.isEnabled()
        assert tab._level42_cfg()["ustar_reference"] is True
        tab.l42_gapfill.setCurrentText("rf")
        assert not tab.l42_ref.isEnabled(), (method, mode)
        assert "ustar_reference" not in tab._level42_cfg()
        assert "Needs the gap-filled NEE from mds" in tab.l42_ref_note.text()
        assert "+ REF" not in tab._stage_statuses()[6][0]
    # Daytime REddyProc reads no gap-filled NEE: the REF runs whatever is picked.
    set_combo_value(tab.l42_method, "daytime")
    set_combo_value(tab.l42_mode, "reddyproc")
    assert tab.l42_ref.isEnabled()
    assert tab._level42_cfg()["ustar_reference"] is True

    # The run check refuses a REF config with a gap-filled NEE not from mds.
    set_combo_value(tab.l42_mode, "oneflux")
    cfg = {**tab._level42_cfg(), "gapfill_method": "rf", "ustar_reference": True}
    problem = tab._l42_problem(cfg, ["mds", "rf"])
    assert problem and "needs the gap-filled NEE from mds" in problem

    # The REF step gets verbose=1, so a library warning about a missing nee_f shows.
    calls = {}
    monkeypatch.setattr(mod, "run_level42_partitioning", lambda data, **kw: data)
    monkeypatch.setattr(mod, "run_level42_ustar_reference",
                        lambda data, **kw: calls.update(kw) or data)
    sentinel = object()
    assert mod.FluxChainTab._run_level42(
        sentinel, {"method": "daytime", "mode": "oneflux", "gapfill_method": "mds",
                   "ustar_reference": True}) is sentinel
    assert calls["verbose"] >= 1 and calls["gapfill_method"] == "mds"


def test_flux_chain_tab_level42_daytime_gapfill_must_have_run(app, configured_site):
    # L425: daytime ONEFlux refuses a "Gap-filled NEE from" method that did not
    # run in Level 4.1, as the nighttime method does. Daytime REddyProc reads
    # none, so it is not checked there.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.partitioning_mode import set_combo_value
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)
    tab.l42_enable.setChecked(True)
    set_combo_value(tab.l42_method, "daytime")
    set_combo_value(tab.l42_mode, "oneflux")
    tab.l42_gapfill.setCurrentText("xgb")
    tab._run()
    assert not tab._running
    assert ("Daytime ONEFlux uses the gap-filled NEE of Level 4.1 method 'xgb', which "
            "did not run") in tab.summary.toPlainText()
    # The single L4.2 run checks the methods that ran in Level 4.1.
    assert tab._level42_plan() is None
    assert "method 'xgb', which did not run" in tab.summary.toPlainText()
    assert tab._l42_problem(tab._level42_cfg(), ["mds", "xgb"]) is None
    set_combo_value(tab.l42_mode, "reddyproc")
    assert tab._l42_problem(tab._level42_cfg(), ["mds"]) is None


def test_ustar_detection_tab(app):
    # Standalone USTAR detection tab: single seasonal detection (moving point)
    # + bootstrap over the years (UstarThresholdDetection), results into table + plot.
    from diive.gui.tabs.ustar_detection import UstarDetectionTab
    from diive.configs.exampledata import load_exampledata_parquet_lae
    df = load_exampledata_parquet_lae()

    tab = UstarDetectionTab()
    tab.widget()
    tab.on_data_loaded(df)
    # Auto-pick should land on real TA / USTAR / SW_IN columns (not cross-match).
    assert tab.ta_col.currentText().upper().startswith("TA")
    assert "USTAR" in tab.ustar_col.currentText().upper()
    assert tab.swin_col.currentText().upper().startswith("SW_IN")
    assert tab.method.currentData() == "oneflux"

    # Single detection (run the worker synchronously, then drain the signal).
    picks = dict(nee_col=tab.nee_col.currentText(), ta_col=tab.ta_col.currentText(),
                 ustar_col=tab.ustar_col.currentText(), swin_col=tab.swin_col.currentText())
    tab._worker(df, picks, tab._mp_kwargs(), None)
    QApplication.processEvents()
    assert tab.table.rowCount() == 5  # 4 seasons + annual
    labels = [tab.table.item(r, 0).text() for r in range(tab.table.rowCount())]
    assert "Annual (max)" in labels

    # Bootstrap path (few iterations) produces a per-year + CUT table, with the
    # per-year methods that gave no thresholds (library failures_) listed.
    cfg = dict(mode="oneflux", n_iter=5, n_jobs=1, percentiles=(16, 50, 84))
    tab._worker(df, picks, tab._mp_kwargs(), cfg)
    QApplication.processEvents()
    labels = [tab.table.item(r, 0).text() for r in range(tab.table.rowCount())]
    assert labels == ["2016", "2017", "CUT (constant)"]
    kind, (_, _, info) = tab._compute_payload(df, picks, tab._mp_kwargs(), cfg)
    assert kind == "bootstrap" and info["failures"]  # the example has one
    for year, fails in info["failures"].items():
        row = labels.index(str(year))
        notes = tab.table.item(row, tab.table.columnCount() - 1).text()
        for m, why in fails.items():
            assert f"{m.upper()} none" in notes
            assert f"{year} {m.upper()}: {why}" in tab.status.text()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "failed" in t.get_text().lower()]


@pytest.mark.parametrize("mode", ["oneflux", "oneflux_mp", "oneflux_cp", "reddyproc"])
def test_ustar_detection_tab_method(app, monkeypatch, mode):
    # Each Method choice reaches UstarThresholdDetection with its mode, the
    # stratification only where the moving point method runs, and the
    # iterations setting as n_iter.
    import diive.gui.tabs.ustar_detection as mod
    from diive.configs.exampledata import load_exampledata_parquet_lae
    df = load_exampledata_parquet_lae().loc["2017"]
    calls = []

    class Spy(mod.UstarThresholdDetection):
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(mod, "UstarThresholdDetection", Spy)
    tab = mod.UstarDetectionTab(); tab.widget(); tab.on_data_loaded(df)
    tab.method.setCurrentIndex(tab.method.findData(mode))
    has_mp = mode in mod.USTAR_MP_MODES
    assert tab.par_box.isEnabled() == has_mp
    # The single seasonal detection is for the moving point method only.
    assert tab.boot_chk.isEnabled() == has_mp and tab.boot_chk.isChecked()
    tab.n_iter.setValue(5)
    tab._run()
    deadline = time.monotonic() + 120
    while tab._runner.is_running and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()
    assert len(calls) == 1
    kw = calls[0]
    assert kw["mode"] == mode
    assert kw["n_iter"] == 5
    assert (kw["mp_kwargs"] is not None) == has_mp
    assert tab.status.text().startswith(f"Bootstrap complete ({mod.USTAR_METHOD_SHORT[mode]}")
    assert tab.table.item(tab.table.rowCount() - 1, 0).text() == "CUT (constant)"
    if mode == "reddyproc":
        assert tab.table.horizontalHeaderItem(1).text() == "p5"  # REddyProc default
        assert "REddyProc 5/5" in tab.table.item(0, tab.table.columnCount() - 1).text()


def test_ustar_detection_tab_state(app):
    # The method round-trips. Projects saved before the method choice ran the
    # moving point method and restore to it. A method without the single
    # detection forces the bootstrap on and gives the choice back afterwards.
    from diive.gui.tabs.ustar_detection import UstarDetectionTab
    tab = UstarDetectionTab(); tab.widget()
    tab.restore_state({"controls": {"boot_chk": False, "n_iter": 100,
                                    "percentiles": "16, 50, 84"}})
    assert tab.method.currentData() == "oneflux_mp"
    assert not tab.boot_chk.isChecked() and tab.boot_chk.isEnabled()
    assert tab.run_btn.text() == "Run detection"
    tab.method.setCurrentIndex(tab.method.findData("oneflux_cp"))
    assert tab.boot_chk.isChecked() and not tab.boot_chk.isEnabled()
    assert tab.run_btn.text() == "Run bootstrap"
    state = tab.save_state()
    assert state["controls"]["method"] == "oneflux_cp"
    tab.method.setCurrentIndex(tab.method.findData("oneflux"))
    assert not tab.boot_chk.isChecked()  # the user's choice is back
    tab2 = UstarDetectionTab(); tab2.widget(); tab2.restore_state(state)
    assert tab2.method.currentData() == "oneflux_cp"
    assert tab2.n_iter.value() == 100
    tab2.method.setCurrentIndex(tab2.method.findData("oneflux_mp"))
    assert not tab2.boot_chk.isChecked()


def test_flux_chain_tab_level33(app, configured_site):
    # L3.3 USTAR filtering: requires an L3.2 step, applies constant thresholds,
    # and exposes per-scenario QCFs.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)

    # Enabling L3.3 without an L3.2 step is rejected up front (no run).
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab._update_run_label()
    assert "3.3" in tab.run_btn.text()
    tab._run()
    assert "requires at least one Level 3.2" in tab.summary.toPlainText()

    # With an L3.2 step, the chain runs through L3.3 and exposes scenarios.
    tab._steps = [HampelParams().step()]
    code = tab._code()
    compile(code, "<gen>", "exec")
    # Percentile labels: the script uses the given-thresholds form of the one
    # L3.3 entry point, which gives the same flags as run_level33_constant_ustar.
    assert "run_level33_ustar_detection(" in code
    assert "thresholds={50: 0.1}" in code

    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, tab._level33_kwargs())
    assert getattr(data.levels, "level33_qcf", None)  # non-empty scenario dict
    assert "CUT_50" in data.levels.filteredseries_level33_qcf
    tab._on_done(data)
    QApplication.processEvents()
    assert "USTAR" in tab.summary.toPlainText()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]

    # USTAR thresholds round-trip through save/restore.
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2.l33_enable.isChecked()
    assert tab2._ustar == [(0.1, "CUT_50")]


def test_flux_chain_tab_pipeline_rail(app):
    # The chain tab is laid out as a pipeline rail (stage cards) + a stacked
    # inspector: selecting a card swaps the stage's controls, status pills reflect
    # the live config, and a run lights the reached cards.
    from diive.gui.tabs.fluxchain import FluxChainTab, _STAGES
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)

    # One card per pipeline stage; selecting one drives the stacked inspector.
    assert len(tab.rail._cards) == len(_STAGES)
    tab._select_stage(3)
    assert tab._pages.currentIndex() == 3

    # Status pills derive from the live controls.
    statuses = tab._stage_statuses()
    assert statuses[0][0] == "FC"                      # input: flux column
    assert statuses[3] == ("none", "off")              # L3.2: no steps yet
    assert statuses[4] == ("off", "off")               # L3.3: disabled
    assert statuses[5] == ("off", "off")               # L4.1: no method

    # Configuring stages updates their pills (kind reflects active/off/warn).
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)
    tab._update_run_label()
    s = tab._stage_statuses()
    assert s[3] == ("1 step", "set")
    assert s[4] == ("1 scenario", "set")
    assert s[5][1] == "set" and "mds" in s[5][0]

    # A run lights every reached card with the green ✓ (through L3.2 here).
    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps)
    tab._on_done(data)
    QApplication.processEvents()
    assert tab.rail._cards[3]._reached          # L3.2 reached
    assert not tab.rail._cards[5]._reached      # L4.1 not run


def test_flux_chain_tab_level2_details(app):
    # The L2 page shows the variables each test reads, exposes the 8 VM97 sub-tests,
    # gates tests on input availability, and the run produces a QCF report.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.flux.postprocessingchain import VM97_SUBTESTS
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)

    # Vars header reflects the detected flux column + base variable.
    assert "FC" in tab.l2_header.text() and "CO2" in tab.l2_header.text()
    # Each test has a column picker seeded to the standard EddyPro column, and
    # the availability marker confirms it's present.
    assert tab.l2_cols["ssitc"][0].currentText() == "FC_SSITC_TEST"
    assert tab.l2_cols["gas_completeness"][1].currentText() == "CO2_NR"
    assert tab.l2_inputs["ssitc"].text().startswith("✓")
    # All 8 VM97 sub-tests are exposed; defaults are spikes + dropout.
    assert set(tab.l2_vm97_checks) == {k for k, _, _ in VM97_SUBTESTS}
    assert tab.l2_vm97_checks["spikes"].isChecked()
    assert not tab.l2_vm97_checks["amplitude"].isChecked()

    # Editing the VM97 sub-tests flows into the L2 settings (all 8 keys present);
    # the column equals the default, so no 'col' override is added.
    tab.l2_vm97_checks["amplitude"].setChecked(True)
    tab.l2_vm97_checks["dropout"].setChecked(False)
    vm97 = tab._level2_settings()["raw_data_screening_vm97"]
    assert vm97["apply"] is True
    assert vm97["amplitude"] is True and vm97["dropout"] is False
    assert set(vm97) == {"apply"} | {k for k, _, _ in VM97_SUBTESTS}

    # Picking a different SSITC column adds a 'col' override to that test's config.
    tab.l2_cols["ssitc"][0].setCurrentText("EXPECT_NR")
    assert tab._level2_settings()["ssitc"]["col"] == "EXPECT_NR"
    tab.l2_cols["ssitc"][0].setCurrentText("FC_SSITC_TEST")  # restore default
    assert "col" not in tab._level2_settings()["ssitc"]

    # Clearing a test's column disables it (and drops it from settings).
    tab.l2_cols["spectral_correction_factor"][0].setCurrentText("")
    assert not tab.l2_checks["spectral_correction_factor"].isEnabled()
    assert "spectral_correction_factor" not in tab._level2_settings()
    tab.l2_cols["spectral_correction_factor"][0].setCurrentText("FC_SCF")  # restore

    # Signal strength has no column chosen -> no entry.
    assert "signal_strength" not in tab._level2_settings()

    # Running L2 fills the QCF report panel (per-test retained/rejected breakdown).
    # Drive the per-level workers synchronously: init, then L2 on its output.
    tab._level_worker({"idx": 0, "kind": "init", "init_kwargs": tab._init_kwargs()},
                      None, df)
    QApplication.processEvents()
    tab._level_worker({"idx": 1, "kind": "level2", "settings": tab._level2_settings()},
                      tab._data, df)
    QApplication.processEvents()
    assert tab._reached == 1
    assert tab.report.toPlainText().strip()
    assert tab.report_copy.isEnabled()
    # The report breaks rejection down per test (QCF screening report).
    assert "OVERALL" in tab.report.toPlainText()

    # VM97 sub-tests + a custom column pick round-trip through save/restore.
    tab.l2_cols["ssitc"][0].setCurrentText("EXPECT_NR")
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2.l2_vm97_checks["amplitude"].isChecked()
    assert not tab2.l2_vm97_checks["dropout"].isChecked()
    assert tab2.l2_cols["ssitc"][0].currentText() == "EXPECT_NR"


def test_flux_chain_tab_level_info(app):
    # Every level page mirrors L2: it shows the column(s) it reads with an
    # availability marker, and lets you pick them (USTAR on Input, storage on
    # L3.1, MDS drivers on L4.1).
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)

    # Input: USTAR column picker, seeded to 'USTAR', flows into init kwargs.
    assert tab.ustarcol.currentText() == "USTAR"
    assert tab._init_kwargs()["ustarcol"] == "USTAR"
    assert tab.ustar_mark.text().startswith("✓")

    # L3.1: the storage marker shows the auto-detected column for the flux.
    assert "SC_SINGLE" in tab.strg_mark.text()       # FC -> SC_SINGLE
    assert tab.strg_mark.text().startswith("✓")

    # L3.3: an info line names the USTAR column it filters on.
    assert "USTAR" in tab.l33_info.text()

    # L4.1: the MDS driver marker reflects the three drivers' availability.
    assert "SW_IN" in tab.mds_mark.text() and "VPD" in tab.mds_mark.text()

    # A non-'USTAR'-named friction-velocity column can be picked and initializes.
    df2 = df.rename(columns={"USTAR": "FRICTION_VEL"})
    tab.on_data_loaded(df2)
    tab.ustarcol.setCurrentText("FRICTION_VEL")
    assert tab._init_kwargs()["ustarcol"] == "FRICTION_VEL"
    data = tab._compute(df2, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs())
    assert data.filteredseries.dropna().count() > 0

    # USTAR-column pick round-trips through save/restore.
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df2)
    tab2.restore_state(state)
    assert tab2.ustarcol.currentText() == "FRICTION_VEL"


def test_flux_chain_tab_level41_layout(app):
    # L4.1 settings are split into per-method sections shown only when the method
    # is enabled, and features use the searchable checkable picker.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)

    # With no method enabled, every settings section is hidden (no clutter).
    assert not tab._l41_shared.isVisibleTo(tab._l41_shared.parent())
    assert not tab._l41_rf.isVisibleTo(tab._l41_rf.parent())
    assert not tab._l41_mds.isVisibleTo(tab._l41_mds.parent())

    # Enabling MDS shows only the MDS section; the RF/XGB shared box stays hidden.
    tab.l41_mds.setChecked(True)
    assert tab._l41_mds.isVisibleTo(tab._l41_mds.parent())
    assert not tab._l41_shared.isVisibleTo(tab._l41_shared.parent())
    assert not tab._l41_rf.isVisibleTo(tab._l41_rf.parent())

    # Enabling RF reveals the shared (features/seed) box + the RF section.
    tab.l41_rf.setChecked(True)
    assert tab._l41_shared.isVisibleTo(tab._l41_shared.parent())
    assert tab._l41_rf.isVisibleTo(tab._l41_rf.parent())

    # Feature picker: filter + select-all acts on the filtered subset only.
    fp = tab.l41_features
    assert fp.count() == len(df.columns)
    fp._filter.setText("VPD")
    fp._select_all()
    picked = fp.selected()
    assert picked and all("VPD" in p for p in picked)
    # Clearing the filter and ticking one more is additive (selection is sticky).
    fp._filter.clear()
    fp.set_selected(picked + [str(df.columns[0])])
    assert set(fp.selected()) == set(picked) | {str(df.columns[0])}


def test_flux_chain_tab_per_level_run(app, configured_site):
    # Each level runs separately, its output feeding the next; the per-level run
    # buttons are gated by how far the chain has reached.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)

    # Before any run: only the Input (init) level button is enabled.
    assert tab._level_run_btns[0].isEnabled()
    assert not tab._level_run_btns[1].isEnabled()
    # Running a downstream level before its predecessor is refused.
    tab._run_level(2)
    assert "Run L2 first" in tab.summary.toPlainText()

    # Run each level in turn on a synchronous worker; the output feeds forward.
    def run(idx):
        plan = tab._level_plan(idx)
        assert plan is not None
        tab._level_worker(plan, tab._data, tab._df)
        QApplication.processEvents()

    run(0)                                  # Input: init_flux_data
    assert tab._data is not None and tab._reached == 0
    assert tab._level_run_btns[1].isEnabled()   # L2 unlocked
    assert not tab._level_run_btns[2].isEnabled()

    run(1)                                  # L2 on the init output
    assert tab._reached == 1
    assert "L2 done" in tab.summary.toPlainText()

    run(2)                                  # L3.1 on the L2 output
    assert tab._reached == 2
    assert any("L3.1" in str(c) for c in tab._data.fpc_df.columns)

    # L3.2 needs steps; add one, then run.
    tab._steps = [HampelParams().step()]
    run(3)
    assert tab._reached == 3
    assert getattr(tab._data.levels, "level32_qcf", None) is not None

    # The rail lights every reached card with the green ✓ up to L3.2.
    assert tab.rail._cards[3]._reached
    assert not tab.rail._cards[4]._reached

    # Re-running an earlier level cascades the deeper state away (reach resets).
    run(2)
    assert tab._reached == 2
    assert not tab.rail._cards[3]._reached


def test_flux_chain_tab_add_level_results(app, configured_site):
    # Each level can push its results (flag/QCF columns + QCF-filtered flux) to
    # the dataset via featuresCreated, after the level has run.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.core.metadata import ATTRS_KEY, DERIVED
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    emitted = {}
    tab.featuresCreated.connect(lambda d: emitted.update(df=d))
    tab.on_data_loaded(df)
    fluxcol = tab.fluxcol.currentText()

    # Before any run, the "Add to dataset" buttons are all disabled.
    assert not tab._level_add_btns[1].isEnabled()

    def run(idx):
        plan = tab._level_plan(idx)
        assert plan is not None
        tab._level_worker(plan, tab._data, tab._df)
        QApplication.processEvents()

    run(0)
    run(1)                                   # L2
    run(2)                                   # L3.1
    assert tab._reached == 2
    # The add buttons for reached levels (L2, L3.1) are now enabled; L3.2 not.
    assert tab._level_add_btns[1].isEnabled()
    assert tab._level_add_btns[2].isEnabled()
    assert not tab._level_add_btns[3].isEnabled()

    # Adding L3.1 emits its flag columns + the level-qualified filtered flux,
    # tagged with DERIVED provenance pointing back at the flux column.
    tab._add_level(2)
    QApplication.processEvents()
    out = emitted["df"]
    assert out is not None and len(out.columns) > 0
    # The filtered flux is level-qualified (storage correction renames FC->NEE at
    # L3.1, so the QCF-filtered flux is e.g. NEE_L3.1_QCF) and a flag col is present.
    assert any(str(c).endswith("_L3.1_QCF") for c in out.columns)
    assert any(str(c).startswith("FLAG_L3.1") for c in out.columns)
    assert fluxcol not in out.columns                     # never clobbers the source
    assert not set(out.columns) & set(df.columns)         # no input column sent back
    prov = out.attrs[ATTRS_KEY]
    assert set(prov) == set(out.columns)
    assert all(prov[c]["origin"] == DERIVED for c in out.columns)
    assert all(prov[c]["parent"] == fluxcol for c in out.columns)


def test_flux_chain_tab_add_keeps_run_and_picks(window, monkeypatch, configured_site):
    # L438: the tab's own "Add to dataset" goes through MainWindow._add_features,
    # which pushes the grown dataset back to the tab. That push only added
    # columns, so the run and the user's column picks stay. A push that changes
    # an input column, or another dataset, still drops the run.
    from PySide6.QtWidgets import QMessageBox
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    # L3.1 also returns the input storage term SC_SINGLE. The Add leaves it
    # out, so it asks nothing ("Replace variables" would be answered No here).
    asked = _answer_question(monkeypatch, QMessageBox.StandardButton.No)
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]
    assert "SC_SINGLE" in df.columns
    window._set_data(df, source="lae.parquet", persist_metadata=False)
    window._open_menu_tab("Flux post-processing chain")
    tab = window._menu_tab_list[-1]
    assert tab._df is window._data  # pushed on open

    # A manual pick that differs from the auto-pick.
    auto = tab.mds_vpd.currentText()
    pick = next(str(c) for c in df.columns if str(c) != auto)
    tab.mds_vpd.setCurrentText(pick)
    assert tab.mds_vpd.currentText() == pick

    def run(idx):
        plan = tab._level_plan(idx)
        assert plan is not None
        tab._level_worker(plan, tab._data, tab._df)
        QApplication.processEvents()

    for idx in (0, 1, 2):
        run(idx)
    assert tab._reached == 2
    data = tab._data

    tab._add_level(2)  # featuresCreated -> MainWindow._add_features -> push
    QApplication.processEvents()
    assert asked == []  # no input column was sent back
    assert window._full_data["SC_SINGLE"].equals(df["SC_SINGLE"])
    added = [c for c in window._full_data.columns if str(c).endswith("_L3.1_QCF")]
    assert added, "the L3.1 columns did not reach the dataset"
    assert all(c in tab._df.columns for c in added)  # the tab got the push
    assert tab._data is data and tab._reached == 2  # the run is kept
    assert tab._level_add_btns[2].isEnabled()
    assert tab._level_run_btns[3].isEnabled()  # L3.2 can run on the kept L3.1
    assert tab.rail._cards[2]._reached
    assert tab.mds_vpd.currentText() == pick

    # A push that changes an input column of the run drops the run, but keeps
    # the picks whose column is still there.
    flux = tab.fluxcol.currentText()
    window._add_features(pd.DataFrame({flux: df[flux] * 2}), confirm_overwrite=False)
    QApplication.processEvents()
    assert tab._data is None and tab._reached == -1
    assert not tab._level_add_btns[2].isEnabled()
    assert not tab._level_run_btns[1].isEnabled()
    assert "dataset changed" in tab.summary.toPlainText()
    assert tab.mds_vpd.currentText() == pick

    # Another dataset (here another month) resets the run as well.
    run(0)
    assert tab._reached == 0
    window._set_data(load_exampledata_parquet_lae_level1_30MIN().loc["2024-08":"2024-08"],
                     source="lae_aug.parquet", persist_metadata=False)
    QApplication.processEvents()
    assert tab._df is window._data
    assert tab._data is None and tab._reached == -1
    assert not tab._level_run_btns[1].isEnabled()


def test_flux_chain_tab_level41(app, configured_site):
    # L4.1 gap-filling: fan out one gap-fill per USTAR scenario. MDS is fast and
    # has no ML training, so drive a real run with it; rf/xgb are checked via codegen.
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)
    # MDS driver combos auto-pick the gap-filled drivers (FLAG_* skipped).
    assert tab.mds_vpd.currentText() == "VPD_T1_47_1_gfXG"
    assert tab.mds_swin.currentText() == "SW_IN_T1_47_1_gfXG"

    # A full chain through L3.3 is required for L4.1.
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]

    # Enabling MDS deepens the run target to 4.1.
    tab.l41_mds.setChecked(True)
    tab._update_run_label()
    assert "4.1" in tab.run_btn.text()

    # Copy-Python renders the full L2 -> L4.1 composable chain (rf+xgb+mds form).
    tab.l41_rf.setChecked(True)
    tab.l41_xgb.setChecked(True)
    feat0 = str(df.columns[0])
    tab.l41_features.set_selected([feat0])
    assert tab.l41_features.selected() == [feat0]
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "run_level41_mds(" in code
    assert "run_level41_rf(" in code and "run_level41_xgb(" in code
    assert code.count("make_level41_engineer(") == 1
    # The random seed is always pinned (this is what makes rf/xgb reproducible),
    # so it appears in both ML calls; untouched hyperparameters are omitted.
    assert code.count("random_state=42") == 2
    assert "n_estimators" not in code  # default -> omitted
    # Editing a hyperparameter + seed flows into the config and the script.
    tab.l41_seed.setValue(7)
    tab.rf_n_est.setValue(350)
    tab.l41_reduce.setChecked(True)
    cfg = tab._level41_cfg()
    assert cfg["rf_kwargs"] == {"random_state": 7, "n_estimators": 350}
    assert cfg["reduce_features"] is True
    code2 = tab._code()
    assert "random_state=7" in code2 and "n_estimators=350" in code2
    assert "reduce_features=True" in code2
    tab.l41_seed.setValue(42); tab.rf_n_est.setValue(100); tab.l41_reduce.setChecked(False)

    # Run MDS only (fast). Drive the synchronous core directly.
    tab.l41_rf.setChecked(False)
    tab.l41_xgb.setChecked(False)
    cfg = tab._level41_cfg()
    assert cfg["methods"] == ["mds"]
    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, tab._level33_kwargs(), cfg)
    cols = data.gapfilled_cols()
    assert "mds" in cols and "CUT_50" in cols["mds"]
    tab._on_done(data)
    QApplication.processEvents()
    assert "Level 4.1 done" in tab.summary.toPlainText()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]

    # The heatmaps view embeds via plot_gapfilled_heatmaps(fig=...).
    tab.l41_view.setCurrentText("Gap-filled heatmaps")
    tab._on_done(data)
    QApplication.processEvents()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Cannot plot" in t.get_text()]

    # Selecting an L4.1 method without features is rejected up front.
    tab.l41_view.setCurrentText("Cumulative comparison")
    tab.l41_rf.setChecked(True)
    tab.l41_mds.setChecked(False)
    tab.l41_features.set_selected([])
    tab._run()
    assert "feature" in tab.summary.toPlainText().lower()

    # L4.1 config round-trips through save/restore (methods + features + drivers).
    tab.l41_rf.setChecked(False)
    tab.l41_mds.setChecked(True)
    tab.l41_features.set_selected([feat0])
    state = tab.save_state()
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2.l41_mds.isChecked()
    assert tab2._level41_cfg()["methods"] == ["mds"]
    assert tab2.l41_features.selected() == tab.l41_features.selected()


def test_flux_chain_tab_level41_mds_driver_qc(app, monkeypatch, configured_site):
    # L4.1 MDS driver QC flags: "(none)" by default (config and script
    # unchanged); a picked flag reaches run_level41_mds and the script, and
    # round-trips through save/restore. Old projects restore to none.
    import diive.gui.tabs.fluxchain as fc
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.column_picker import NONE_ITEM
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]
    vpd_flag = "FLAG_VPD_T1_47_1_gfXG_ISFILLED"

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)
    assert tab.mds_vpd.currentText() == "VPD_T1_47_1_gfXG"

    # Default: no QC, nothing extra in the config or the script.
    assert all(c.currentText() == NONE_ITEM for c in tab._mds_qc.values())
    assert not any(k.endswith("_qc") for k in tab._level41_cfg()["mds"])
    assert "_qc=" not in tab._code()
    # The VPD driver's own flag column is offered right after "(none)".
    assert tab._mds_qc["vpd"].itemText(1) == vpd_flag

    tab._mds_qc["vpd"].setCurrentText(vpd_flag)
    cfg = tab._level41_cfg()
    assert cfg["mds"]["vpd_qc"] == vpd_flag
    assert "swin_qc" not in cfg["mds"] and "ta_qc" not in cfg["mds"]
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert f"vpd_qc={vpd_flag!r}," in code

    # A real run through L4.1 passes the flag column to the library.
    seen = []
    real = fc.run_level41_mds

    def spy(data, **kw):
        seen.append(kw)
        return real(data, **kw)

    monkeypatch.setattr(fc, "run_level41_mds", spy)
    data = tab._compute(df, tab._init_kwargs(), tab._level2_settings(),
                        tab._level31_kwargs(), tab._steps, tab._level33_kwargs(), cfg)
    assert seen and seen[0]["vpd_qc"] == vpd_flag
    assert "swin_qc" not in seen[0] and "ta_qc" not in seen[0]
    assert "CUT_50" in data.gapfilled_cols()["mds"]

    # Save/restore round-trips the pick; an older project without the key -> none.
    state = tab.save_state()
    assert state["controls"]["mds_vpd_qc"] == vpd_flag
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._mds_qc["vpd"].currentText() == vpd_flag
    assert tab2._level41_cfg()["mds"]["vpd_qc"] == vpd_flag
    old = dict(state, controls={k: v for k, v in state["controls"].items()
                                if not k.endswith("_qc")})
    tab2.restore_state(old)
    assert tab2._mds_qc["vpd"].currentText() == NONE_ITEM
    assert "vpd_qc" not in tab2._level41_cfg()["mds"]


def test_flux_chain_tab_level41_mds_mode(app, monkeypatch, configured_site):
    # L4.1 MDS mode: 'diive' by default, always written to the config and the
    # script, passed to run_level41_mds, saved as the value. Chain projects saved
    # before the option used the plain mean and restore to 'oneflux'.
    import diive.gui.tabs.fluxchain as fc
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)

    assert tab.mds_mode.currentText() == "diive (Vekuri 2023 mean)"
    cfg = tab._level41_cfg()
    assert cfg["mds"]["mode"] == "diive"
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "mode='diive'," in code

    # _run_level41 hands the mode to the library (spy: no real gap-filling).
    seen = []
    monkeypatch.setattr(fc, "run_level41_mds",
                        lambda data, **kw: seen.append(kw) or data)
    assert tab._run_level41("data", cfg) == "data"
    assert seen[-1]["mode"] == "diive"

    tab.mds_mode.setCurrentText("ONEFlux (bit for bit)")
    cfg = tab._level41_cfg()
    assert cfg["mds"]["mode"] == "oneflux"
    assert "mode='oneflux'," in tab._code()
    tab._run_level41("data", cfg)
    assert seen[-1]["mode"] == "oneflux"

    tab.mds_mode.setCurrentText("REddyProc")
    cfg = tab._level41_cfg()
    assert cfg["mds"]["mode"] == "reddyproc"
    assert "mode='reddyproc'," in tab._code()
    tab._run_level41("data", cfg)
    assert seen[-1]["mode"] == "reddyproc"
    tab.mds_mode.setCurrentText("ONEFlux (bit for bit)")

    state = tab.save_state()
    assert state["controls"]["mds_mode"] == "oneflux"
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    assert tab2.mds_mode.currentData() == "diive"
    tab2.restore_state(state)
    assert tab2.mds_mode.currentData() == "oneflux"
    # An older chain project (no mds_mode key) restores to 'oneflux'.
    tab3 = FluxChainTab(); tab3.widget(); tab3.on_data_loaded(df)
    tab3.restore_state(dict(state, controls={k: v for k, v in state["controls"].items()
                                             if k != "mds_mode"}))
    assert tab3.mds_mode.currentData() == "oneflux"


def test_flux_chain_tab_level41_mds_fill_long_gaps(app, monkeypatch, configured_site):
    # "Fill long gaps" follows the MDS mode (the library default None) until
    # the user clicks it. Only a choice that differs from the mode default
    # reaches run_level41_mds and the script. The choice round-trips.
    import diive.gui.tabs.fluxchain as fc
    from diive.gui.tabs.fluxchain import FluxChainTab
    from diive.gui.widgets.stepwise_method_params import HampelParams
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]

    tab = FluxChainTab(); tab.widget(); tab.on_data_loaded(df)
    tab._steps = [HampelParams().step()]
    tab.l33_enable.setChecked(True)
    tab._ustar = [(0.1, "CUT_50")]
    tab.l41_mds.setChecked(True)
    assert tab.mds_fill.isChecked()                     # mode diive
    tab.mds_mode.setCurrentText("ONEFlux (bit for bit)")
    assert not tab.mds_fill.isChecked()                 # follows the mode
    assert "fill_long_gaps" not in tab._level41_cfg()["mds"]
    assert "fill_long_gaps" not in tab._code()

    tab.mds_fill.click()                                # the user keeps them filled
    assert tab.mds_fill.isChecked()
    cfg = tab._level41_cfg()
    assert cfg["mds"]["fill_long_gaps"] is True
    code = tab._code()
    compile(code, "<gen>", "exec")
    assert "fill_long_gaps=True," in code
    seen = []
    monkeypatch.setattr(fc, "run_level41_mds", lambda data, **kw: seen.append(kw) or data)
    tab._run_level41("data", cfg)
    assert seen[-1]["fill_long_gaps"] is True
    tab.mds_mode.setCurrentText("REddyProc")            # the choice stays
    assert tab.mds_fill.isChecked() and "fill_long_gaps" not in tab._level41_cfg()["mds"]
    tab.mds_mode.setCurrentText("ONEFlux (bit for bit)")

    state = tab.save_state()
    assert state["controls"]["mds_fill_long_gaps"] is True
    tab2 = FluxChainTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2.mds_fill.isChecked()
    assert tab2._level41_cfg()["mds"]["fill_long_gaps"] is True
    # A project saved before the option follows the mode.
    tab3 = FluxChainTab(); tab3.widget(); tab3.on_data_loaded(df)
    tab3.restore_state(dict(state, controls={k: v for k, v in state["controls"].items()
                                             if k != "mds_fill_long_gaps"}))
    assert tab3.mds_mode.currentData() == "oneflux" and not tab3.mds_fill.isChecked()


def test_stepwise_method_params_run_on_detector(app):
    # Every stepwise method-params widget must produce a {method, kwargs} step that
    # StepwiseOutlierDetection actually accepts and runs — this guards the kwarg
    # mapping (which differs from the raw-detector tabs) against the library API.
    import diive as dv
    from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
    from diive.flux.postprocessingchain import level32_to_code
    from diive.gui.widgets.stepwise_method_params import STEP_METHODS

    df = dv.variables.generate_noisy_timeseries(
        start_date="2024-01-01", periods=48 * 20, freq="30min",
        trend_slope=0.01, seasonal_strength=9, noise_level=2, outlier_fraction=0.1)
    df.index.name = "TIMESTAMP_END"
    coords = dict(site_lat=46.8, site_lon=8.6, utc_offset=1)

    steps = []
    for cls in STEP_METHODS:
        widget = cls()
        step = widget.step()
        assert hasattr(StepwiseOutlierDetection, step["method"])
        steps.append(step)
        # output_middle_timestamp=False keeps the input index (GUI alignment path).
        det = StepwiseOutlierDetection(dfin=df, col="observed_value",
                                       output_middle_timestamp=False, **coords)
        getattr(det, step["method"])(**step["kwargs"])
        det.addflag()
        assert det.flags.shape[1] == 1  # exactly one committed flag

    # A Hampel day/night step (per-period thresholds) also runs.
    from diive.gui.widgets.stepwise_method_params import HampelParams
    hp = HampelParams()
    hp.dn_cb.setChecked(True)
    det = StepwiseOutlierDetection(dfin=df, col="observed_value",
                                   output_middle_timestamp=False, **coords)
    getattr(det, hp.step()["method"])(**hp.step()["kwargs"])
    det.addflag()
    assert det.flags.shape[1] == 1

    # The collected steps render a compilable L3.2 script.
    code = level32_to_code(
        init_kwargs=dict(fluxcol="FC", site_lat=46.6, site_lon=9.8, utc_offset=1),
        level2_settings={"ssitc": {"apply": True, "setflag_timeperiod": None}},
        level31_kwargs={}, level32_steps=steps)
    compile(code, "<gen>", "exec")


def test_all_menu_items_have_icons(window):
    # Every (non-separator) menu entry carries a drawn icon. Menus live as inline
    # header dropdown buttons in the Studio shell.
    from PySide6.QtWidgets import QToolButton
    count = 0
    for btn in window._header.findChildren(QToolButton, "headermenu"):
        menu = btn.menu()
        if menu is None:
            continue
        for action in menu.actions():
            if action.isSeparator():
                continue
            count += 1
            assert not action.icon().isNull(), action.text()
    assert count >= 12  # File/Data/Plot/Outliers/Flux/Analyze/Settings/Help entries


def test_icon_glyphs_are_identical_at_every_device_pixel_ratio(app, monkeypatch):
    # A QPainter on a paint device carrying a devicePixelRatio applies that
    # transform itself. `_canvas` scaling by the ratio on top of that drew every
    # glyph at `dpr` times its size, so the 16-unit artwork ran off its box —
    # invisible at 100% display scaling, plainly wrong on a scaled 4K screen.
    from PySide6.QtGui import QColor

    import diive.gui.icons as icons

    def ink_box(icon_factory, dpr):
        monkeypatch.setattr(icons, "_device_pixel_ratio", lambda: dpr)
        img = icon_factory().pixmap(16, 16).toImage()
        pts = [(x, y) for x in range(img.width()) for y in range(img.height())
               if QColor(img.pixelColor(x, y)).alpha() > 40]
        assert pts, "glyph drew no ink at all"
        n = img.width()
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        # As fractions of the icon box, so the ratios are directly comparable.
        return tuple(round(v / n, 2)
                     for v in (min(xs), min(ys), max(xs), max(ys)))

    for factory in (icons.close_icon, icons._ln_folder, icons._ln_gear):
        boxes = {dpr: ink_box(factory, dpr) for dpr in (1.0, 1.5, 2.0)}
        assert len(set(boxes.values())) == 1, boxes
        # ... and it stays inside its box rather than running off an edge.
        left, top, right, bottom = boxes[2.0]
        assert left >= 0.02 and top >= 0.02
        assert right <= 0.98 and bottom <= 0.98


def test_multi_panel_render_leaves_update_disabled(window):
    # L152: re-applying each panel's own settings during a render, or switching
    # the panel pills, fired settings.changed and re-enabled Update plot.
    window._open_menu_tab("Diel cycle")
    tab = window._menu_tab_list[-1]
    tab._on_selected("Tair_f", True)
    QApplication.processEvents()
    assert tab._panels == ["NEE_CUT_REF_f", "Tair_f"]
    tab.panel_pills.changed.emit(1)
    tab.settings.dc_agg.setCurrentText("Median")  # panels now differ
    assert tab.update_btn.isEnabled() is True
    tab.update_btn.click()
    QApplication.processEvents()
    assert tab.update_btn.isEnabled() is False
    assert tab.settings.dc_agg.currentText() == "Median"  # active panel's controls back
    tab.panel_pills.changed.emit(0)
    assert tab.settings.dc_agg.currentText() == "Mean"
    assert tab.update_btn.isEnabled() is False
    tab.settings.dc_agg.setCurrentText("Max")  # a real edit still marks it dirty
    assert tab.update_btn.isEnabled() is True


def test_diel_cycle_tab(window):
    from diive.gui.icons import menu_icon
    assert not menu_icon("Diel cycle").isNull()
    window._open_menu_tab("Diel cycle")
    tab = window._menu_tab_list[-1]
    assert tab._panels  # default variable rendered
    fig = tab.canvas.fig
    assert not [t for a in fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    vals = tab.settings.values()
    assert {"agg", "band", "each_month"} <= set(vals)
    # Defaults: mean curve, SD band, one curve per month.
    assert vals["agg"] == "mean" and vals["band"] == "sd" and vals["each_month"] is True
    assert "legend_loc" in vals["_format"]  # chrome now lives in the shared Format group
    # Ctrl+click stacks a second variable (shared time-of-day x-axis): one
    # subplot per variable, each with its own settings sub-tab (panel pills).
    tab._on_selected("Tair_f", True)
    QApplication.processEvents()
    assert tab._panels == ["NEE_CUT_REF_f", "Tair_f"]
    assert len([a for a in tab.canvas.fig.axes]) == 2  # one subplot per variable
    assert set(tab._panel_settings) == {"NEE_CUT_REF_f", "Tair_f"}
    assert tab.panel_pills.isVisibleTo(tab.widget())  # per-var settings sub-tabs
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    # Each variable's settings sub-tab is independent: a median curve on Tair_f
    # must not change the mean curve kept for NEE.
    tab.panel_pills.changed.emit(1)  # switch the controls to the Tair_f panel
    tab.settings.dc_agg.setCurrentText("Median")
    tab.update_btn.click()
    QApplication.processEvents()
    tab.panel_pills.changed.emit(0)  # back to NEE
    assert tab.settings.dc_agg.currentText() == "Mean"
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Per-month colouring: with "one curve per month" (default), the GUI must
    # pass color=None so DielCycle auto-colours each month distinctly.
    tab._on_selected("Tair_f", False)  # single panel, active panel synced
    QApplication.processEvents()
    tab.settings.dc_curves.setCurrentText("One curve per month")
    tab.update_btn.click()  # params apply on the button, not on edit
    QApplication.processEvents()
    ax = tab.canvas.fig.axes[0]
    line_colors = {tuple(l.get_color()) if not isinstance(l.get_color(), str) else l.get_color()
                   for l in ax.get_lines()}
    assert len(line_colors) > 1  # months drawn in different colours, not all one
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Every aggregation x band option renders without error (overall = one curve).
    tab.settings.dc_curves.setCurrentText("One curve overall")
    for agg_label in ("Mean", "Median", "Min", "Max", "25th percentile", "75th percentile"):
        tab.settings.dc_agg.setCurrentText(agg_label)
        for band_label in ("± SD", "± SE", "IQR (25-75%)", "Min-Max", "None"):
            tab.settings.dc_band.setCurrentText(band_label)
            tab.update_btn.click()
            QApplication.processEvents()
            assert not [t for a in tab.canvas.fig.axes for t in a.texts
                        if "Cannot plot" in t.get_text()]

    # Colour scheme + markers reach the plot.
    tab.settings.dc_curves.setCurrentText("One curve per month")
    tab.settings.dc_colorscheme.setCurrentText("Viridis")
    tab.settings.dc_marker.setChecked(True)
    tab.update_btn.click()
    QApplication.processEvents()
    assert tab.settings.values()["cmap"] == "viridis"
    assert tab.settings.values()["marker"] is True
    assert any(l.get_marker() not in (None, "None", "") for l in tab.canvas.fig.axes[0].get_lines())

    # Shared legend across stacked panels: with 5 variables the layout holds and
    # only one panel carries the legend. Make every panel per-month so they all
    # carry a 12-entry legend if it were not shared.
    tab.settings.dc_curves.setCurrentText("One curve per month")
    tab._panels = ["NEE_CUT_REF_f", "Tair_f", "VPD_f", "Reco_CUT_REF", "GPP_CUT_REF_f"]
    tab._sync_panel_settings(active="NEE_CUT_REF_f")
    tab._render()
    QApplication.processEvents()
    main_axes = [a for a in tab.canvas.fig.axes]
    assert len(main_axes) == 5
    legended = [a for a in main_axes if a.get_legend() is not None]
    assert len(legended) == 1  # one shared legend, not one per panel
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Legend column count is automatic from the month count (12 months -> 3 cols).
    leg = legended[0].get_legend()
    assert leg._ncols == 3


def test_scatter_tab(window):
    from diive.gui.icons import menu_icon
    assert not menu_icon("Scatter XY").isNull()
    window._open_menu_tab("Scatter XY")
    tab = window._menu_tab_list[-1]
    # Seeded with X, Y (2 vars) -> plain scatter renders.
    assert len(tab._xyz) >= 2
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    sc_vals = tab.settings.values()
    assert {"nbins", "binagg", "cmap", "show_colorbar", "markersize", "alpha",
            "vmin", "vmax", "_format", "_axes"} <= set(sc_vals)
    assert "title" in sc_vals["_format"]  # chrome moved into the shared Format group
    # Add a third variable (Z) -> colour scatter (extra colorbar axis).
    tab._xyz = ["Tair_f", "NEE_CUT_REF_f", "VPD_f"]
    tab._render()
    QApplication.processEvents()
    assert len(tab.canvas.fig.axes) >= 2  # scatter + colorbar
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    assert tab.settings.sc_z.currentText() == "VPD_f"  # colour dropdown reflects it

    # Picking via the dropdowns drives the role assignment but does NOT re-render
    # on its own -- it marks the plot dirty (enables Update plot).
    tab._render()  # clean slate (button disabled)
    assert tab.update_btn.isEnabled() is False
    tab.settings.sc_x.setCurrentText("VPD_f")
    QApplication.processEvents()
    assert tab._xyz[0] == "VPD_f"
    assert tab.update_btn.isEnabled() is True  # dirty, awaiting the button
    # Clearing the colour dropdown drops Z -> plain 2-variable scatter (on update).
    tab.settings.sc_z.setCurrentIndex(0)  # "(none)"
    QApplication.processEvents()
    assert len(tab._xyz) == 2
    tab.update_btn.click()
    QApplication.processEvents()
    # Proof the click re-rendered rather than leaving the colour scatter up: the
    # colorbar axes is gone (2 axes -> 1).
    assert len(tab.canvas.fig.axes) == 1
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Marker size / opacity reach the scatter collection.
    tab.settings.sc_markersize.setValue(80)
    tab.settings.sc_alpha.setValue(0.3)
    tab._render()
    QApplication.processEvents()
    sax = tab.canvas.fig.axes[0]
    coll = sax.collections[0]
    assert abs(coll.get_sizes()[0] - 80) < 1e-6
    assert abs(coll.get_alpha() - 0.3) < 1e-6
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Reverse-colormap toggle flips the cmap name (GUI-only _r suffix).
    tab.settings.sc_cmap.setCurrentText("viridis")
    tab.settings.sc_reverse_cmap.setChecked(True)
    assert tab.settings.values()["cmap"] == "viridis_r"

    # GUI-only Axes pass: invert Y and a Y limit apply to the data axis.
    tab.settings.sc_reverse_cmap.setChecked(False)
    tab.settings.ax_invert_y.setChecked(True)
    tab.settings.ax_ymin.setText("0")
    tab.settings.ax_ymax.setText("5")
    tab._render()
    QApplication.processEvents()
    sax = tab.canvas.fig.axes[0]
    lo, hi = sax.get_ylim()
    assert lo > hi  # inverted
    assert {round(lo), round(hi)} == {0, 5}
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Copy Python lives in the title bar and emits a runnable ScatterXY snippet.
    from diive.gui.widgets.copy_button import CopyPythonButton
    assert isinstance(tab.copy_btn, CopyPythonButton)
    code = tab._python_code()
    assert "dv.plotting.ScatterXY(" in code and ".plot(" in code
    assert tab._xyz[0] in code and tab._xyz[1] in code

    # Update plot is dirty-gated: a setting edit enables it, a render clears it.
    tab._render()
    assert tab.update_btn.isEnabled() is False
    tab.settings.sc_markersize.setValue(55)
    assert tab.update_btn.isEnabled() is True
    tab.update_btn.click()
    QApplication.processEvents()
    assert tab.update_btn.isEnabled() is False
    # `_render` disables the button as its FIRST statement, so the line above
    # holds even if the render then crashed. The new marker size on the drawn
    # collection is what actually proves the click rendered.
    assert abs(tab.canvas.fig.axes[0].collections[0].get_sizes()[0] - 55) < 1e-6


def test_cumulative_year_tab(window):
    from diive.gui.icons import menu_icon
    assert not menu_icon("Cumulative year").isNull()
    window._open_menu_tab("Cumulative year")
    tab = window._menu_tab_list[-1]
    assert tab._panels
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    vals = tab.settings.values()
    assert {"show_reference", "highlight_year", "digits_after_comma"} <= set(vals)
    assert vals["highlight_year"] is None  # "none" -> no highlight
    # Highlight year is a dropdown populated from the data's years.
    items = [tab.settings.cy_highlight.itemText(i)
             for i in range(tab.settings.cy_highlight.count())]
    assert items[0] == "none"
    assert "2021" in items  # the example data's year is offered
    tab.settings.cy_show_reference.setChecked(True)
    tab.settings.cy_highlight.setCurrentText("2021")
    prev_axes = list(tab.canvas.fig.axes)
    n_lines_before = len(prev_axes[0].lines)
    tab.update_btn.click()  # params apply on the button, not on edit
    QApplication.processEvents()
    # `values()` only reads the widgets back, so it cannot tell a redraw from a
    # crashed one -- the rebuilt Axes and the extra reference line can.
    assert _axes_replaced(tab.canvas, prev_axes)
    assert len(tab.canvas.fig.axes[0].lines) > n_lines_before  # reference curve added
    assert tab.settings.values()["highlight_year"] == 2021
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]


def test_ridgeline_and_plot_icons(window):
    from diive.gui.icons import plot_menu_icon
    # Every Plot-menu method gets a non-empty drawn icon.
    for label in ("Heatmap date/time", "Heatmap year/month", "Time series", "Ridgeline"):
        assert not plot_menu_icon(label).isNull()

    window._open_menu_tab("Ridgeline")
    tab = window._menu_tab_list[-1]
    # Ridgeline manages its own figure layout (not the canvas constrained one).
    assert tab.canvas.auto_layout is False
    assert tab._panels  # default variable rendered
    fig = tab.canvas.fig
    assert len(fig.axes) > 1  # one density ridge per period
    assert not [t for a in fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    # Single-variable: ctrl+click does not add a comparison panel.
    tab._on_selected("Tair_f", True)
    QApplication.processEvents()
    assert tab._panels == ["Tair_f"]


def test_hexbin_tab(window):
    from diive.gui.icons import plot_menu_icon
    assert not plot_menu_icon("Hexbin").isNull()

    window._open_menu_tab("Hexbin")
    tab = window._menu_tab_list[-1]
    QApplication.processEvents()
    # Seeds three roles (driver/driver/flux) and renders a hexbin on open.
    assert len(tab._xyz) == 3
    fig = tab.canvas.fig
    assert fig.axes and fig.axes[0].collections  # hexbin polycollection drawn
    assert not [t for a in fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    # Role dropdowns reflect the assignment.
    assert tab.settings._role_combos[0].currentText() == tab._xyz[0]
    assert tab.settings._role_combos[2].currentText() == tab._xyz[2]

    # Roles come from the dropdowns; clicking the variable list is a no-op for
    # role-picked plots (it must not disturb the assignment).
    x0 = tab._xyz[0]
    tab._on_selected(x0, False)
    QApplication.processEvents()
    assert tab._xyz[0] == x0 and len(tab._xyz) == 3
    # Reassigning a role via its dropdown updates the assignment.
    combo = tab.settings._role_combos[0]
    other = next(combo.itemText(i) for i in range(combo.count())
                 if combo.itemText(i) and combo.itemText(i) not in tab._xyz)
    combo.setCurrentText(other)
    QApplication.processEvents()
    assert tab._xyz[0] == other and len(tab._xyz) == 3


def test_gap_dashboard_tab(window):
    import types
    import matplotlib.dates as mdates
    from diive.gui.icons import menu_icon
    assert not menu_icon("Gaps & coverage").isNull()

    window._open_menu_tab("Gaps & coverage")
    tab = window._menu_tab_list[-1]
    # run_with_loading defers the compute one tick; flush it.
    for _ in range(50):
        QApplication.processEvents()

    # Defaults to the gappiest variable so the dashboard is useful on open.
    assert tab._target == "NEE_CUT_84_orig"
    fig = tab.canvas.fig
    assert len(fig.axes) >= 2  # availability heatmap + gap timeline (+ colorbars)
    assert not [t for a in fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    # Stat cards (minus trailing stretch) and a populated long-gap table.
    assert tab.stats_layout.count() - 1 == 6
    n_rows = tab.table.rowCount()
    assert n_rows > 0

    # Clickable gap map, table -> highlight overlay on the timeline.
    tab.table.selectRow(0)
    QApplication.processEvents()
    assert len(tab._highlight) == 2  # span + ring

    # Clickable gap map, timeline click -> nearest gap highlighted + row selected.
    g0 = tab._long_gaps.iloc[0]
    ev = types.SimpleNamespace(
        inaxes=tab._timeline_ax,
        xdata=mdates.date2num(g0["GAP_START"]),
        ydata=float(g0["GAP_LENGTH"]))
    tab._on_click(ev)
    QApplication.processEvents()
    assert len(tab._highlight) == 2
    sel = tab.table.selectionModel().selectedRows()
    assert sel and sel[0].row() == 0

    # Raising the long-gap threshold lists fewer gaps (library recompute).
    tab.threshold.setValue(tab.threshold.value() * 4)
    tab._threshold_debounce.flush()  # the recompute waits for the value to settle
    for _ in range(50):
        QApplication.processEvents()
    assert tab.table.rowCount() < n_rows

    # Single-instance: re-opening focuses the existing tab.
    window._open_menu_tab("Gaps & coverage")
    assert _tabs(window).count("Gaps & coverage") == 1


def test_driver_explorer_tab(window):
    from diive.gui.icons import menu_icon
    assert not menu_icon("Driver explorer").isNull()

    window._open_menu_tab("Driver explorer")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)

    # Opens on a flux target, ranks the other variables, shows the top scatter.
    assert tab._target == "NEE_CUT_REF_f"
    assert tab._ranked is not None and len(tab._ranked) > 0
    assert tab.table.rowCount() == len(tab._ranked)
    assert tab.stats_layout.count() - 1 == 6  # stat cards
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    # Ranked by |corr| descending (no lag scan yet -> all lags 0).
    abs_corr = tab._ranked["ABS_CORR"].to_numpy()
    assert (abs_corr[:-1] >= abs_corr[1:]).all()
    assert (tab._ranked["BEST_LAG"] == 0).all()

    # Lag scan applies on the button and can pick non-zero lags.
    tab.max_lag.setValue(6)
    tab.rank_btn.click()
    _wait_for_worker(tab)
    assert int(tab._ranked["BEST_LAG"].abs().max()) <= 6
    assert (tab._ranked["BEST_LAG"] != 0).any()

    # Click a ranked driver -> target-vs-driver scatter renders.
    tab.table.selectRow(min(3, tab.table.rowCount() - 1))
    QApplication.processEvents()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    assert tab.canvas.fig.axes  # a scatter axis exists

    # Single-instance: re-opening focuses the existing tab.
    window._open_menu_tab("Driver explorer")
    assert _tabs(window).count("Driver explorer") == 1


def _gate_driver_ranking(monkeypatch):
    """Make the Driver explorer's first ranking wait for `gate.set()`, so a test
    can act while a compute is in flight. Returns (gate, targets ranked)."""
    from diive.gui.tabs.drivers import DriverExplorerTab

    real = DriverExplorerTab._compute_payload
    gate = threading.Event()
    ranked = []

    def gated(df, target, method_label, max_lag):
        ranked.append(target)
        if len(ranked) == 1:
            gate.wait(30)
        return real(df, target, method_label, max_lag)

    monkeypatch.setattr(DriverExplorerTab, "_compute_payload", staticmethod(gated))
    return gate, ranked


def test_driver_explorer_draws_only_the_newest_selection(window, monkeypatch):
    # The ranking runs on a worker thread. Clicking through variables while it
    # runs must end with the last one's ranking drawn, never an older one's.
    from diive.gui.widgets.variable_delegate import LOADING_ROLE, NAME_ROLE

    gate, ranked = _gate_driver_ranking(monkeypatch)
    window._open_menu_tab("Driver explorer")
    tab = window._menu_tab_list[-1]
    first = tab._target
    others = [str(c) for c in window._data.select_dtypes("number").columns
              if str(c) != first][:2]
    tab._on_select(others[0])
    tab._on_select(others[1])

    # The GUI thread is free and shows the busy cue on the newest selection.
    assert tab._runner.is_busy
    assert tab._root.testAttribute(Qt.WidgetAttribute.WA_SetCursor)
    items = [tab.varpanel.list.item(i) for i in range(tab.varpanel.list.count())]
    loading = [it.data(NAME_ROLE) for it in items if it.data(LOADING_ROLE)]
    assert loading == [others[1]]

    gate.set()
    _wait_for_worker(tab)
    assert ranked == [first, others[1]]  # the middle request never ran
    assert tab._target == others[1]
    drivers = set(tab._ranked["DRIVER"])
    assert others[1] not in drivers and first in drivers  # ranking of the newest target
    # Busy cue and cursor are gone once the result is drawn.
    assert not any(it.data(LOADING_ROLE) for it in items)
    assert not tab._root.testAttribute(Qt.WidgetAttribute.WA_SetCursor)


def test_driver_explorer_shows_a_worker_failure_on_the_canvas(window, monkeypatch):
    from diive.gui.tabs.drivers import DriverExplorerTab

    def broken(*_request):
        raise ValueError("ranking exploded")

    monkeypatch.setattr(DriverExplorerTab, "_compute_payload", staticmethod(broken))
    window._open_menu_tab("Driver explorer")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)
    msgs = [t.get_text() for a in tab.canvas.fig.axes for t in a.texts]
    assert any("ranking exploded" in m for m in msgs)
    assert not tab._root.testAttribute(Qt.WidgetAttribute.WA_SetCursor)


def test_driver_explorer_closed_mid_run_ignores_the_late_result(window, monkeypatch):
    # Closing the tab deletes its widgets while the ranking still runs. The tab
    # object itself is kept alive here (the worst case: its handlers are still
    # connected), so the late result must be dropped without touching them.
    gate, _ranked = _gate_driver_ranking(monkeypatch)
    window._open_menu_tab("Driver explorer")
    tab = window._menu_tab_list[-1]
    assert tab._runner.is_busy
    drawn = []
    tab._render_payload = drawn.append
    window._on_tab_close(window._tabwidget.indexOf(tab.widget()))
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(tab._root)

    gate.set()
    _wait_for_worker(tab)
    assert drawn == []  # nothing rendered into the deleted widgets


def test_seasonal_trend_tab(app):
    # Needs several years (annual STL needs >= 2 cycles), so build a standalone
    # tab with multi-year data instead of the one-year `window` fixture.
    from diive.gui.tabs.seasonaltrend import SeasonalTrendTab
    from diive.gui.icons import menu_icon
    assert not menu_icon("Seasonal trend & anomalies").isNull()

    df = dv.load_exampledata_parquet().loc["2018":"2022"]  # 5 years
    tab = SeasonalTrendTab()
    tab.widget()
    tab.on_data_loaded(df)
    _wait_for_worker(tab)

    # Decomposition view: STL ran (regression — it used to always raise) and the
    # four component panels drew.
    assert tab._target == "Tair_f"
    assert tab._decomp is not None
    assert tab._decomp["strength"] > 0.4
    strength_stl = tab._decomp["strength"]
    fig = tab.canvas.fig
    assert len(fig.axes) == 4
    assert not [t for a in fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    assert tab.stats_layout.count() - 1 == 6  # stat cards
    assert (tab.ref_start.value(), tab.ref_end.value()) == (2018, 2022)

    # Anomaly view renders a single bar chart vs the reference period.
    tab.view.setCurrentText("Yearly anomalies")
    QApplication.processEvents()
    assert len(tab.canvas.fig.axes) == 1
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Switching method recomputes on the Update button.
    tab.view.setCurrentText("Decomposition")
    tab.method.setCurrentText("Classical")
    tab.update_btn.click()
    _wait_for_worker(tab)
    assert tab._decomp is not None
    # A crashed re-render would leave the one-panel anomaly chart up and keep the
    # STL result in `_decomp`, so check the four panels are back and the Classical
    # decomposition really replaced the STL one.
    assert len(tab.canvas.fig.axes) == 4
    assert tab._decomp["strength"] != strength_stl
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]


def test_seasonal_trend_anomalies_leave_out_partial_years(app):
    # #449: a year without its winter showed up as a warm anomaly. Now a year
    # with a month below the minimum coverage is left out and named in the title.
    from diive.gui.tabs.seasonaltrend import SeasonalTrendTab

    df = dv.load_exampledata_parquet().loc["2018":"2022"].copy()
    df.loc["2021-01-01":"2021-03-31", "Tair_f"] = float("nan")  # three months missing
    df.loc["2020-01-01":"2020-01-20", "Tair_f"] = float("nan")  # January 35 % covered
    tab = SeasonalTrendTab()
    tab.widget()
    tab.on_data_loaded(df)
    _wait_for_worker(tab)
    tab.view.setCurrentText("Yearly anomalies")
    QApplication.processEvents()

    assert tab.min_coverage.value() == 50
    assert list(tab._yearly.index) == [2018, 2019, 2022]
    assert tab._yearly.name == "Tair_f"
    assert [y for y, _ in tab._left_out_years()] == [2020, 2021]
    title = tab.canvas.fig.axes[0].get_title()
    assert "2020 (35 %)" in title and "2021 (0 %)" in title
    assert (tab.ref_start.value(), tab.ref_end.value()) == (2018, 2022)

    # A lower minimum brings back the year with a sparse month, without a recompute;
    # a year with empty months stays out
    tab.min_coverage.setValue(30)
    assert not tab._computing()
    assert list(tab._yearly.index) == [2018, 2019, 2020, 2022]
    assert "2021 (0 %)" in tab.canvas.fig.axes[0].get_title()
    assert "min_month_coverage=0.3" in tab._python_code()
    assert tab.save_state()["controls"]["min_coverage"] == 30


def test_seasonal_trend_short_data_graceful(window):
    # The window fixture has one year -> annual decomposition can't run. The tab
    # must show a friendly message (not crash), and the anomaly view still works.
    window._open_menu_tab("Seasonal trend & anomalies")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)
    assert tab._decomp is None
    msgs = [t.get_text() for a in tab.canvas.fig.axes for t in a.texts]
    assert any("2 years" in m for m in msgs)
    prev_axes = list(tab.canvas.fig.axes)
    tab.view.setCurrentText("Yearly anomalies")
    QApplication.processEvents()
    # "the anomaly view still works" has to be shown, not inferred from silence:
    # a crashed view switch leaves the "needs 2 years" message on the canvas, and
    # that message contains no "Cannot plot" either.
    assert _axes_replaced(tab.canvas, prev_axes)
    msgs = [t.get_text() for a in tab.canvas.fig.axes for t in a.texts]
    assert not any("2 years" in m for m in msgs)  # decomposition message gone
    assert tab.canvas.fig.axes[0].patches  # anomaly bars drawn
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]


def _record_seasonal_renders(tab):
    """Replace the tab's render with a recorder of which variable each drawn
    result belongs to (the yearly series carries the target's name)."""
    drawn = []
    tab._render_payload = lambda payload: drawn.append(payload["yearly"].name)
    return drawn


def test_process_runner_uses_one_reused_worker_process(app):
    # Jobs run in a separate process that is started once and then reused.
    # Stdlib functions stand in for payloads: they pickle by name.
    import operator
    import os
    from types import SimpleNamespace
    from diive.gui.widgets.worker import ProcessLatestRunner

    runner = ProcessLatestRunner()
    done, failed = [], []
    runner.done.connect(done.append)
    runner.failed.connect(failed.append)
    waitable = SimpleNamespace(_runner=runner)

    runner.submit(os.getpid)
    _wait_for_worker(waitable)
    runner.submit(os.getpid)
    _wait_for_worker(waitable)
    assert len(done) == 2 and done[0] == done[1] != os.getpid()

    # Newest request wins: the first job runs to its end, the middle request
    # is replaced before it starts, and only the last result is delivered.
    done.clear()
    runner.submit(eval, "__import__('time').sleep(0.3) or 'first'")
    runner.submit(eval, "'middle'")
    runner.submit(eval, "'last'")
    _wait_for_worker(waitable)
    assert done == ["last"]

    # A payload's exception comes back as `failed` with its message.
    runner.submit(operator.truediv, 1, 0)
    _wait_for_worker(waitable)
    assert failed == ["division by zero"]

    # A job function that cannot be pickled fails instead of hanging.
    failed.clear()
    runner.submit(lambda: 1)
    _wait_for_worker(waitable)
    assert len(failed) == 1 and "local object" in failed[0]


def test_seasonal_trend_draws_only_the_newest_selection(window):
    # STL holds the GIL, so the tab computes in the worker process.
    from diive.gui.widgets.worker import ProcessLatestRunner

    window._open_menu_tab("Seasonal trend & anomalies")
    tab = window._menu_tab_list[-1]
    assert isinstance(tab._runner, ProcessLatestRunner)
    _wait_for_worker(tab)
    drawn = _record_seasonal_renders(tab)
    names = [str(c) for c in window._data.select_dtypes("number").columns
             if str(c) != "Tair_f"][:3]
    for name in names:
        tab._on_select(name)
    assert tab._runner.is_busy
    _wait_for_worker(tab)
    # The first job was already running and finished, but its result was
    # stale by then; the middle request never ran.
    assert drawn == [names[-1]]
    assert tab._target == names[-1]
    assert not tab._root.testAttribute(Qt.WidgetAttribute.WA_SetCursor)


def test_seasonal_trend_shows_a_worker_process_failure(window, monkeypatch):
    # The payload raises in the worker process (no DatetimeIndex); the
    # message must still reach the canvas.
    from diive.gui.tabs.seasonaltrend import SeasonalTrendTab

    monkeypatch.setattr(
        SeasonalTrendTab, "_compute_request",
        lambda self: (pd.Series([1.0, 2.0], name="x"), "x", "STL", False))
    window._open_menu_tab("Seasonal trend & anomalies")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)
    msgs = [t.get_text() for a in tab.canvas.fig.axes for t in a.texts]
    assert any("Cannot compute" in m and "DatetimeIndex" in m for m in msgs)
    assert not tab._root.testAttribute(Qt.WidgetAttribute.WA_SetCursor)


def test_seasonal_trend_closed_mid_run_ignores_the_late_result(window):
    window._open_menu_tab("Seasonal trend & anomalies")
    tab = window._menu_tab_list[-1]
    assert tab._runner.is_busy  # the default variable is still computing
    drawn = _record_seasonal_renders(tab)
    window._on_tab_close(window._tabwidget.indexOf(tab.widget()))
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(tab._root)
    _wait_for_worker(tab)
    assert drawn == []

    # Reopening gets a new tab that computes in the same worker process.
    window._open_menu_tab("Seasonal trend & anomalies")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)
    assert tab._yearly.name == "Tair_f"


def test_seasonal_trend_data_push_cancels_the_running_job(window):
    window._open_menu_tab("Seasonal trend & anomalies")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)
    drawn = _record_seasonal_renders(tab)
    other = next(str(c) for c in window._data.select_dtypes("number").columns
                 if str(c) != "Tair_f")
    tab._on_select(other)
    assert tab._runner.is_busy
    # The new frame reselects the default; the job for `other` is dropped.
    tab.on_data_loaded(window._data.iloc[:500])
    _wait_for_worker(tab)
    assert drawn == ["Tair_f"]


def test_seasonal_trend_save_restore(window):
    from diive.gui.tabs.seasonaltrend import SeasonalTrendTab

    window._open_menu_tab("Seasonal trend & anomalies")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)
    other = next(str(c) for c in window._data.select_dtypes("number").columns
                 if str(c) != "Tair_f")
    tab.method.setCurrentText("Classical")
    tab.robust.setChecked(True)
    tab._on_select(other)
    _wait_for_worker(tab)
    state = tab.save_state()

    tab2 = SeasonalTrendTab()
    tab2.widget()
    tab2.on_data_loaded(window._data)
    _wait_for_worker(tab2)
    tab2.restore_state(state)
    _wait_for_worker(tab2)
    assert tab2._target == other
    assert tab2.method.currentText() == "Classical"
    assert tab2.robust.isChecked()
    assert tab2._yearly.name == other and tab2._method_label == "Classical"


def test_worker_process_shutdown_drops_a_running_job_quietly(app):
    # On quit the app stops the worker at once instead of waiting for the job;
    # the dropped job ends as `failed("CancelledError")`, and the next job
    # starts a fresh worker.
    import os
    from types import SimpleNamespace
    from diive.gui.widgets.worker import ProcessLatestRunner, shutdown_process_pool

    runner = ProcessLatestRunner()
    done, failed = [], []
    runner.done.connect(done.append)
    runner.failed.connect(failed.append)
    waitable = SimpleNamespace(_runner=runner)
    runner.submit(os.getpid)
    _wait_for_worker(waitable)
    first_pid = done[0]

    runner.submit(eval, "__import__('time').sleep(60)")
    time.sleep(0.5)  # let the job reach the worker
    t0 = time.monotonic()
    shutdown_process_pool()
    _wait_for_worker(waitable, timeout=10)
    assert time.monotonic() - t0 < 10
    assert failed == ["CancelledError"]

    runner.submit(os.getpid)
    _wait_for_worker(waitable)
    assert done[-1] not in (first_pid, os.getpid())


def test_spectrogram_tab(window):
    from diive.gui.icons import menu_icon
    assert not menu_icon("Spectrogram").isNull()

    window._open_menu_tab("Spectrogram")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)

    assert tab._target == "NEE_CUT_REF_f"
    assert tab._spec is not None
    assert round(tab._rec_per_day) == 48  # half-hourly -> 48 records/day
    fig = tab.canvas.fig
    qmesh = [c for a in fig.axes for c in a.collections
             if c.__class__.__name__ == "QuadMesh"]
    assert qmesh  # spectrogram mesh drawn
    assert not [t for a in fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    # The explanation text is present.
    assert "cycle" in tab.explanation.text()

    # Window length applies on Update (recompute -> different segmentation).
    before = tab._spec["power"].shape
    tab.nperseg.setValue(128)
    tab.update_btn.click()
    _wait_for_worker(tab)
    assert tab._spec["power"].shape != before

    # Max cycles/day and the colormap restyle the drawn mesh in place: y-limit
    # and colormap change, no new mesh is built.
    mesh = tab._mesh
    assert mesh is not None
    tab.max_freq.setValue(2.0)
    QApplication.processEvents()
    assert round(tab.canvas.fig.axes[0].get_ylim()[1], 1) == 2.0
    tab.cmap.setCurrentText("magma")
    QApplication.processEvents()
    assert tab._mesh is mesh and mesh.axes in tab.canvas.fig.axes
    assert mesh.get_cmap().name == "magma"
    assert round(mesh.axes.get_ylim()[1], 1) == 2.0

    # A new variable is drawn with the current view settings.
    tab._on_select("Tair_f")
    _wait_for_worker(tab)
    assert tab._mesh is not mesh
    assert tab._mesh.get_cmap().name == "magma"
    assert round(tab._mesh.axes.get_ylim()[1], 1) == 2.0

    # Single-instance.
    window._open_menu_tab("Spectrogram")
    assert _tabs(window).count("Spectrogram") == 1


def test_data_profile_tab_profiles_on_a_worker(window):
    window._open_menu_tab("Data profile")
    tab = window._menu_tab_list[-1]
    _wait_for_worker(tab)
    ncols = window._data.shape[1]
    assert tab.table.rowCount() == ncols
    assert tab.stats_layout.count() - 1 == 8  # dataset cards (minus stretch)
    assert tab.count_lbl.text() == f"{ncols} variables"
    assert not tab._root.testAttribute(Qt.WidgetAttribute.WA_SetCursor)

    # Two pushes in a row: only the newer frame's profile is drawn.
    df = window._data
    tab.on_data_loaded(df)
    assert tab.count_lbl.text() == "Profiling…"
    tab.on_data_loaded(df.iloc[:, :5])
    _wait_for_worker(tab)
    assert tab.table.rowCount() == 5
    assert {tab.table.item(r, 0).text() for r in range(5)} == {str(c) for c in df.columns[:5]}

    # The filter still applies to the redrawn table and survives save/restore.
    needle = str(df.columns[0])
    tab.restore_state({"filter": needle})
    assert tab.save_state() == {"filter": needle}
    for r in range(5):
        name = tab.table.item(r, 0).text()
        assert tab.table.isRowHidden(r) == (needle.lower() not in name.lower())


def test_histogram_tab(window):
    from diive.gui.icons import menu_icon
    assert not menu_icon("Histogram").isNull()

    window._open_menu_tab("Histogram")
    tab = window._menu_tab_list[-1]
    for _ in range(40):
        QApplication.processEvents()

    assert tab._panels  # default variable rendered
    fig = tab.canvas.fig
    assert not [t for a in fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    assert len(fig.axes) >= 2  # histogram + z-score twiny axis
    vals = tab.settings.values()
    assert {"n_bins", "highlight_peak", "show_zscores", "show_counts"} <= set(vals)

    # Single-variable (like the ridgeline): Ctrl+click replaces, never stacks.
    tab._on_selected("Tair_f", True)
    QApplication.processEvents()
    assert tab._panels == ["Tair_f"]
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]

    # Settings apply on the Update button (no z-score axis when disabled).
    tab.settings.hist_nbins.setValue(30)
    tab.settings.hist_zscores.setChecked(False)
    tab.settings.hist_info.setChecked(False)
    tab.update_btn.click()
    for _ in range(20):
        QApplication.processEvents()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts if "Cannot plot" in t.get_text()]
    assert len(tab.canvas.fig.axes) == 1  # twiny gone with z-scores off


def test_splash_screen(app):
    from PySide6.QtWidgets import QSplashScreen
    from diive.gui.splash import make_splash_pixmap, create_splash, AUTHOR, SUPPORTERS
    # Artwork renders to a non-empty, high-DPI-aware pixmap.
    pm = make_splash_pixmap(2.0)
    assert not pm.isNull()
    assert pm.devicePixelRatio() == 2.0 and pm.width() > 0
    # Author is baked in; supporters list exists (empty by default, extensible).
    assert AUTHOR == "Lukas Hörtnagl"
    assert isinstance(SUPPORTERS, list)
    # create_splash returns a ready QSplashScreen.
    splash = create_splash(app)
    assert isinstance(splash, QSplashScreen)
    assert not splash.pixmap().isNull()

    # Help > About reuses the same artwork as a modal dialog.
    from PySide6.QtWidgets import QLabel
    from diive.gui.splash import _AboutDialog, _WIDTH, _HEIGHT
    dlg = _AboutDialog()
    assert dlg.isModal()
    assert (dlg.width(), dlg.height()) == (_WIDTH, _HEIGHT)
    has_art = [l for l in dlg.findChildren(QLabel)
               if l.pixmap() is not None and not l.pixmap().isNull()]
    assert has_art  # the splash pixmap is shown
    dlg.accept()


def test_launch_shows_splash_before_importing_the_main_window():
    """`launch` paints the splash first, then imports `diive.gui.app`.

    That import is most of the startup time, so a splash made inside `run` only
    appeared once it was over. A stand-in `diive.gui.app` records what `run`
    receives. Fresh interpreter, since this session imported the real module.
    """
    import pathlib
    import subprocess

    code = """
import importlib.abc, importlib.util, sys
import diive.gui.splash as sp
order = []
_orig = sp.create_splash
def create_splash(app):
    order.append("splash")
    return _orig(app)
sp.create_splash = create_splash
def run(app, splash):
    order.append("run: splash visible" if splash.isVisible() else "run: no splash")
    return 0
class StandIn(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name == "diive.gui.app":
            return importlib.util.spec_from_loader(name, self)
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        order.append("import diive.gui.app")
        module.run = run
sys.meta_path.insert(0, StandIn())
import diive.gui
assert diive.gui.launch() == 0
print(order)
"""
    root = pathlib.Path(__file__).resolve().parent.parent
    env = dict(os.environ, PYTHONPATH=str(root), QT_QPA_PLATFORM="offscreen")
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=root,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == str(
        ["splash", "import diive.gui.app", "run: splash visible"])


def test_appearance_singleton(window):
    window._open_menu_tab("Appearance")
    window._open_menu_tab("Appearance")
    assert _tabs(window).count("Appearance") == 1


def test_project_settings_tab(window):
    from diive.gui import site
    # Lives under the Settings menu and opens a single instance.
    window._open_menu_tab("Project settings")
    window._open_menu_tab("Project settings")
    assert _tabs(window).count("Project settings") == 1
    tab = window._menu_tab_list[-1]
    # Entering + saving stores the values app-wide for later use by functions.
    tab.name.setText("CH-DAV")
    tab.author.setText("Jane Doe")
    tab.description.setPlainText("Test project notes.")
    tab.lat.setValue(46.8153)
    tab.lon.setValue(9.8559)
    tab.utc.setValue(1)
    tab._save()
    assert site.manager.configured
    assert site.manager.author == "Jane Doe"
    assert site.manager.description == "Test project notes."
    # Author + description round-trip through the persistence dict (config + project).
    assert site.manager.as_dict()["author"] == "Jane Doe"
    restored = site.SiteManager()
    restored.load_dict(site.manager.as_dict())
    assert restored.author == "Jane Doe"
    assert restored.description == "Test project notes."
    assert site.manager.latitude == 46.8153
    assert site.manager.longitude == 9.8559
    assert site.manager.utc_offset == 1
    # Persistence round-trips through the as_dict/load_dict pair.
    from diive.gui.site import SiteManager
    restored = SiteManager()
    restored.load_dict(site.manager.as_dict())
    assert restored.as_dict() == site.manager.as_dict()
    # Reset the process-wide singleton so other tests start clean.
    site.manager.update(name="", latitude=0.0, longitude=0.0, elevation=0.0,
                        utc_offset=0)
    site.manager.configured = False


def test_keep_vars_subset():
    df = dv.load_exampledata_parquet()
    wanted = [df.columns[3], df.columns[0]]  # out-of-order on purpose
    out = dv.keep_vars(df, wanted)
    assert list(out.columns) == wanted          # order preserved
    assert out.shape[0] == df.shape[0]          # rows untouched
    assert df.shape[1] > out.shape[1]           # input untouched (still full)
    import pytest as _pt
    with _pt.raises(ValueError):
        dv.keep_vars(df, ["does_not_exist"])


def test_select_variables_tab_updates_overview(window):
    tw = window._tabwidget
    window._open_menu_tab("Select variables")
    sel = window._menu_tab_list[-1]
    n_all = sel.available.list.count()
    assert n_all == window._data.shape[1]
    assert hasattr(sel, "subsetSelected")

    names = [str(c) for c in window._data.columns]
    sel._select(names[5])
    sel._select(names[1])
    # Moved out of "available" into "selected".
    assert sel.available.list.count() == n_all - 2
    assert sel.selected.names() == [names[5], names[1]]

    sel._confirm()  # what the Confirm button does
    QApplication.processEvents()
    # The Overview is hidden behind the picker, so it catches up when shown.
    tw.setCurrentIndex(0)
    QApplication.processEvents()
    overview = window._tabs[0]
    assert overview.varpanel.names() == [names[5], names[1]]


def test_select_variables_subset_is_app_wide(window):
    """The subset narrows `_data` for every (non-pinned) tab, not just the
    Overview; the picker keeps the full list and reset restores everything."""
    names = [str(c) for c in window._full_data.columns]
    n_all = window._full_data.shape[1]

    # A pinned tab must keep its full dataset after a subset is applied.
    window._open_menu_tab("Time series")
    pinned = window._menu_tab_list[-1]
    window._toggle_pin(pinned)
    pushed = []
    pinned.on_data_loaded = lambda df, created=None: pushed.append(df)

    window._apply_var_subset([names[5], names[1]])
    QApplication.processEvents()
    assert pushed == []  # frozen: never received the narrowed dataset
    # Every non-pinned tab now sees only the 2-column data.
    assert list(window._data.columns) == [names[5], names[1]]
    assert window._reset_subset_act.isEnabled()
    # The picker opted into the full record, so it can still re-add the others.
    window._open_menu_tab("Select variables")
    sel = window._menu_tab_list[-1]
    assert sel.available.list.count() + sel.selected.list.count() == n_all
    assert sel.selected.names() == [names[5], names[1]]  # reflects active subset

    window._reset_var_subset()
    QApplication.processEvents()
    assert window._data.shape[1] == n_all
    assert not window._reset_subset_act.isEnabled()


def test_pin_freezes_menu_tab(window):
    window._open_menu_tab("Time series")
    tab = window._menu_tab_list[-1]

    window._toggle_pin(tab)  # what the right-click "Pin" does
    assert tab in window._pinned

    # A pinned tab is skipped by data pushes; unpinning re-syncs it once.
    calls = []
    tab.on_data_loaded = lambda df, created=None: calls.append(df)
    window._apply_range()
    QApplication.processEvents()
    assert calls == []                       # frozen: no push received
    window._toggle_pin(tab)                  # unpin -> re-sync
    QApplication.processEvents()
    assert len(calls) == 1


def test_pinned_tab_does_not_see_columns_added_later(window):
    """With no active range `_data` *is* `_full_data` — the very frame already
    pushed to every tab — so adding a column in place leaked it into pinned tabs
    that `_push_data` deliberately skips. Every mutation must rebind instead."""
    from diive.events import Event
    from diive.gui import events

    events.manager.clear()
    window._open_menu_tab("Time series")
    tab = window._menu_tab_list[-1]

    held = []
    tab.on_data_loaded = lambda df, created=None: held.append(df)
    window._apply_range()                  # the frame the tab now holds
    QApplication.processEvents()
    frozen = held[-1]
    window._toggle_pin(tab)

    # (a) an engineered/derived column (every tab's "Add" goes through here)
    new = window._full_data[["Tair_f"]].rename(columns={"Tair_f": "PINTEST"})
    window._add_features(new)
    QApplication.processEvents()
    assert "PINTEST" in window._full_data.columns   # the dataset has it ...
    assert "PINTEST" not in frozen.columns          # ... the frozen tab does not

    # (b) an event flag column (the other in-place writer). Re-sync first, so this
    # half is judged on its own frame and not on the one (a) already rebound away.
    window._toggle_pin(tab)                # unpin -> receives the current frame
    QApplication.processEvents()
    frozen = held[-1]
    window._toggle_pin(tab)                # pin again
    events.manager.add(Event("PinEv", window._full_data.index.min()))
    QApplication.processEvents()
    assert "EVENT_PinEv" in window._full_data.columns
    assert "EVENT_PinEv" not in frozen.columns
    events.manager.clear()


def test_hampel_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Hampel filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    # Run the worker directly (synchronous) instead of the background thread.
    series = window._data[var]
    tab._worker(series, dict(window_length=48 * 13, n_sigma=5.5,
                             use_differencing=True, separate_day_night=False), True)
    QApplication.processEvents()
    cleaned, flag = f"{var}_HAMPEL", f"FLAG_{var}_OUTLIER_HAMPEL_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]

    # The cleaned (bottom) panel autoscales its y-axis to the outlier-free range:
    # its y-axis is independent of the spike-stretched top panel, while the time
    # x-axis stays linked for synchronized pan/zoom.
    top, bot = tab.canvas.fig.axes[0], tab.canvas.fig.axes[1]
    assert not bot.get_shared_y_axes().joined(top, bot)
    assert bot.get_shared_x_axes().joined(top, bot)

    n_before = window._data.shape[1]
    tab._add()  # what "Add cleaned + flag to dataset" does
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    # The flag is 0 (ok) / 2 (outlier); the cleaned series drops the flagged rows.
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_metadata_provenance_from_outlier_run(window):
    from diive.core.metadata import DERIVED, FAVORITE, MODIFIED, ORIGINAL
    from diive.gui import metadata_store

    store = metadata_store.manager.store
    var = "Tair_f"
    # Freshly loaded columns carry an "original" baseline.
    assert store.get(var).origin == ORIGINAL

    window._open_menu_tab("Hampel filter")
    tab = window._menu_tab_list[-1]
    tab._select(var)
    series = window._data[var]
    tab._worker(series, dict(window_length=48 * 13, n_sigma=5.5,
                             use_differencing=True, separate_day_night=False), True)
    QApplication.processEvents()
    tab._add()
    QApplication.processEvents()

    cleaned, flag = f"{var}_HAMPEL", f"FLAG_{var}_OUTLIER_HAMPEL_TEST"
    md = store.get(cleaned)
    assert md.origin == MODIFIED
    assert md.parents == [var]
    assert "hampel" in md.tags
    assert len(md.provenance) >= 1  # >=1: a shared window may run this twice
    assert store.get(flag).origin == DERIVED

    # User tags persist (favorite); provenance tags do not round-trip.
    metadata_store.manager.add_user_tag(var, FAVORITE)
    saved = store.user_tags()
    assert saved.get(var) == [FAVORITE]
    assert cleaned not in saved  # function-set "hampel" tag is not persisted

    # Favorites float to the top of the variable list (re-sorted on the tag's
    # `changed` signal), so the first row is now a favorite.
    QApplication.processEvents()
    assert metadata_store.manager.is_favorite(
        tab.varpanel.list.item(0).data(Qt.ItemDataRole.UserRole))


def test_metadata_tags_are_per_dataset(window):
    import numpy as np
    import pandas as pd

    from diive.gui import metadata_store
    store = metadata_store.manager.store

    idx = window._data.index[:50]
    var = str(window._data.columns[0])
    # Load a real (persisted) dataset — the example auto-load is intentionally
    # clean and unpersisted, so it can't serve as "dataset one" here.
    df1 = pd.DataFrame({var: np.arange(len(idx), dtype=float)}, index=idx)
    window._set_data(df1, source="dataset one")
    key_a = window._dataset_key
    assert key_a == "dataset one"
    metadata_store.manager.add_user_tag(var, "ds1tag")
    assert "ds1tag" in store.get(var).tags

    # A different dataset that happens to share the column name must NOT inherit
    # dataset 1's tag (tags are namespaced by dataset, not by variable name).
    df2 = pd.DataFrame({var: np.arange(len(idx), dtype=float)}, index=idx)
    window._set_data(df2, source="dataset two")
    QApplication.processEvents()
    assert "ds1tag" not in store.get(var).tags

    # Re-loading the first dataset (same key + column) restores its tag.
    df3 = pd.DataFrame({var: np.arange(len(idx), dtype=float)}, index=idx)
    window._set_data(df3, source=key_a)
    QApplication.processEvents()
    assert "ds1tag" in store.get(var).tags


def test_metadata_explorer_clear_all(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from diive.gui import metadata_store
    store = metadata_store.manager.store

    window._open_menu_tab("Metadata explorer")
    tab = window._menu_tab_list[-1]
    var = str(window._data.columns[0])
    tab._select(var)
    metadata_store.manager.add_user_tag(var, "favorite")
    metadata_store.manager.add_user_tag(var, "lukas")
    store.set_description(var, "a note")
    assert store.user_data()["tags"]

    # Confirm the (destructive) dialog, then clear.
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    tab._clear_all()
    QApplication.processEvents()
    assert store.user_data() == {"tags": {}, "descriptions": {}}


def test_metadata_edit_navigation_from_varlist(window):
    from diive.gui import metadata_store

    var = str(window._data.columns[2])
    # What a variable-list "Edit metadata…" right-click triggers.
    metadata_store.manager.request_edit(var)
    QApplication.processEvents()
    explorers = [t for t in window._menu_tab_list
                 if getattr(t, "_menu_label", None) == "Metadata explorer"]
    assert len(explorers) == 1                 # opened the (single-instance) tab
    assert explorers[0]._current == var        # focused on the clicked variable

    # Requesting another variable focuses the same tab and reselects.
    var2 = str(window._data.columns[3])
    metadata_store.manager.request_edit(var2)
    QApplication.processEvents()
    explorers = [t for t in window._menu_tab_list
                 if getattr(t, "_menu_label", None) == "Metadata explorer"]
    assert len(explorers) == 1
    assert explorers[0]._current == var2


def test_metadata_explorer_clear_one_via_right_click(window):
    from diive.gui import metadata_store
    store = metadata_store.manager.store

    window._open_menu_tab("Metadata explorer")
    tab = window._menu_tab_list[-1]
    keep = str(window._data.columns[0])
    target = str(window._data.columns[1])
    for var in (keep, target):
        metadata_store.manager.add_user_tag(var, "favorite")
        store.set_description(var, "note")
    tab._select(target)

    # The panel's right-click "Remove all tags & note" emits clearRequested.
    tab.varpanel.clearRequested.emit(target)
    QApplication.processEvents()
    assert not store.get(target).tags - {"original"}  # only auto baseline remains
    assert store.get(target).description == ""
    assert "favorite" in store.get(keep).tags          # other variable untouched


def test_metadata_example_data_loads_clean(window):
    from diive.gui import metadata_store
    store = metadata_store.manager.store

    var = str(window._data.columns[0])
    key = "example data (CH-DAV)"
    # Pretend a stale example entry was persisted from a previous session.
    window._saved_metadata[key] = {"tags": {var: ["favorite"]}, "descriptions": {}}

    window._load_example()  # reload the bundled example
    QApplication.processEvents()

    assert "favorite" not in store.get(var).tags        # not applied — clean
    assert key not in window._saved_metadata            # stale entry purged
    assert window._dataset_key is None                  # example isn't persisted


def test_project_save_and_open(window, tmp_path, monkeypatch):
    from diive.core.io import project as projmod
    from diive.gui import app as appmod
    from diive.gui import metadata_store, site
    from PySide6.QtWidgets import QFileDialog
    store = metadata_store.manager.store

    var = str(window._data.columns[0])
    metadata_store.manager.add_user_tag(var, "favorite")
    store.set_description(var, "important variable")
    site.manager.update(name="X", latitude=46.8, longitude=9.8,
                        elevation=1000.0, utc_offset=1)

    folder = tmp_path / "Proj.diive"
    assert window._write_project(folder, "Proj")
    assert projmod.is_project(folder)

    # Change state, then open the project back — it must restore everything.
    window._load_example()  # clears tags + project + (here) the site is changed too
    site.manager.update(name="Y", latitude=0.0, longitude=0.0,
                        elevation=0.0, utc_offset=0)
    assert "favorite" not in store.get(var).tags
    assert window._project_dir is None

    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(folder)))
    window._open_project()
    window._wait_for_io()  # the read runs on the worker thread
    QApplication.processEvents()

    assert window._project_name == "Proj"
    assert window._project_dir == folder
    assert "favorite" in store.get(var).tags
    assert store.get(var).description == "important variable"
    assert site.manager.latitude == 46.8           # site restored from the project
    assert var in [str(c) for c in window._data.columns]


def test_project_keeps_database_path_not_app_settings(window, tmp_path, monkeypatch):
    """The InfluxDB config path is saved with the project only, never in the app
    settings, so a fresh start without a project shows an empty field."""
    from diive.gui import config, db
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(db.manager, "dirconf", "D:/somewhere/configs")
    folder = tmp_path / "Db.diive"
    assert window._write_project(folder, "Db")

    db.manager.dirconf = ""
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(folder)))
    window._open_project()
    window._wait_for_io()
    QApplication.processEvents()
    assert db.manager.dirconf == "D:/somewhere/configs"

    saved = {}
    monkeypatch.setattr(config, "save_config", saved.update)
    window.close()
    assert saved and "database" not in saved


def test_event_manager_load_dict_clears_on_empty(app):
    """L93: loading empty event data must clear, not keep the previous events.

    `load_dict` returned early on a falsy dict, so opening a project with no events
    left the previous project's events standing. Both callers pass `{}` when there is
    nothing saved (`project.extras.get("events") or {}` on project open), so the
    project path was the one that leaked.
    """
    from diive.gui import events as _events
    from diive.events import Event

    mgr = _events.manager
    mgr.load_dict({})                                  # start from a known state
    mgr.add(Event("Stale", "2021-01-05"))
    assert len(mgr.events) == 1

    seen = []
    mgr.changed.connect(lambda: seen.append(len(mgr.events)))
    try:
        mgr.load_dict({})                              # a project carrying no events
        assert mgr.events == [], "an empty load must clear the previous events"
        assert seen == [0], "and must announce the change, like the non-empty path"

        # A non-empty load still restores, so the guard is not a blanket wipe.
        mgr.load_dict({"events": [Event("Fresh", "2021-02-05").to_dict()]})
        assert [e.name for e in mgr.events] == ["Fresh"]
    finally:
        mgr.changed.disconnect()
        mgr.load_dict({})


def test_project_load_does_not_materialise_previous_events(window, tmp_path, monkeypatch):
    """Opening a project must build *its* event columns on the incoming data, once.
    Loading the project's events only after `_set_data` meant the outgoing
    session's events were materialised on the new data first, then replaced."""
    from diive.events import Event
    from diive.gui import events
    from PySide6.QtWidgets import QFileDialog

    events.manager.clear()
    events.manager.add(Event("Proj", window._full_data.index.min()))
    folder = tmp_path / "Events.diive"
    assert window._write_project(folder, "Events")

    # A different session: another event, and the project's is gone.
    events.manager.clear()
    events.manager.add(Event("Stale", window._full_data.index.min()))

    seen = []
    original = window._sync_event_columns

    def spy():
        seen.append(sorted(ev.flag_name for ev in events.manager.events))
        return original()

    window._sync_event_columns = spy
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(folder)))
    window._open_project()
    window._wait_for_io()  # the read runs on the worker thread
    QApplication.processEvents()
    del window._sync_event_columns  # restore the bound method

    assert seen  # the load did reconcile the columns
    assert ["EVENT_Proj"] in seen                          # ... for this project
    assert all("EVENT_Stale" not in call for call in seen)  # ... and never the old one
    assert "EVENT_Proj" in window._full_data.columns
    assert "EVENT_Stale" not in window._full_data.columns
    events.manager.clear()


def test_frameless_resize_cursor_no_int_error(app):
    # Regression: PySide6 Qt.Edge flags aren't int()-able; the helper must use
    # `.value` (the eventFilter previously raised TypeError on every mouse move).
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QWidget

    from diive.gui.widgets.frameless import FramelessResizeHelper
    w = QWidget(); w.resize(400, 300)
    h = FramelessResizeHelper(w, w)
    assert h._cursor_for(h._edges(QPoint(2, 2))) == Qt.CursorShape.SizeFDiagCursor
    assert h._cursor_for(h._edges(QPoint(2, 150))) == Qt.CursorShape.SizeHorCursor
    assert h._cursor_for(h._edges(QPoint(200, 150))) == Qt.CursorShape.ArrowCursor
    assert h._edges(QPoint(200, 150)).value == 0  # interior -> no edge


def test_frameless_helper_does_not_pin_its_window(app):
    """The resize helper must not keep its window alive (L105).

    The helper is parented to the grip, which is a child of the window, so
    storing the window strongly closes a window -> grip -> helper -> window
    cycle. Measured with the cyclic collector switched off, so only refcounting
    can free the window: with a strong reference all three windows survived the
    ``del``, with the weakref none do.
    """
    import weakref

    from PySide6.QtWidgets import QMainWindow, QWidget

    from diive.gui.widgets.frameless import FramelessResizeHelper

    class _Shell(QMainWindow):
        def __init__(self):
            super().__init__()
            root = QWidget()
            self.setCentralWidget(root)
            self._resize_helper = FramelessResizeHelper(self, root)

    refs = []
    gc.disable()
    try:
        for _ in range(3):
            w = _Shell()
            refs.append(weakref.ref(w))
            del w
    finally:
        gc.enable()
    assert [r() for r in refs] == [None, None, None]


def test_frameless_resize_starts_native_resize(app):
    # The weakref must still resolve: an edge press hands the edges off to the
    # native resize and consumes the event; an interior press does neither.
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QMainWindow, QWidget

    from diive.gui.widgets.frameless import FramelessResizeHelper

    win = QMainWindow()
    win.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
    root = QWidget()
    win.setCentralWidget(root)
    win.resize(400, 300)
    helper = FramelessResizeHelper(win, root)
    win.show()
    app.processEvents()

    started = []
    win.windowHandle().startSystemResize = lambda edges: started.append(edges)

    def press(x, y):
        ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(x, y),
                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier)
        return helper.eventFilter(root, ev)

    assert press(root.width() - 2, root.height() // 2) is True
    assert started[-1].value == Qt.Edge.RightEdge.value
    assert press(root.width() // 2, root.height() // 2) is False
    assert len(started) == 1
    shiboken6.delete(win)


def test_startup_loads_example_when_no_project(window):
    # The fixture builds MainWindow() with no saved project -> example data.
    assert window._data is not None
    assert window._project_dir is None


def test_startup_reopens_last_project(window, tmp_path, monkeypatch):
    from diive.gui import metadata_store
    from diive.gui.app import MainWindow
    store = metadata_store.manager.store

    var = str(window._data.columns[0])
    metadata_store.manager.add_user_tag(var, "favorite")
    folder = tmp_path / "Proj.diive"
    window._write_project(folder, "Proj")

    # A fresh window told this is the last project reopens it on startup
    # (and must NOT fall back to the example data).
    def _boom():
        raise AssertionError("example data should not be loaded")
    monkeypatch.setattr("diive.load_exampledata_parquet", _boom)

    win2 = MainWindow(config={"last_project": str(folder)})
    try:
        QApplication.processEvents()
        assert win2._project_name == "Proj"
        assert win2._project_dir == folder
        assert "favorite" in store.get(var).tags
    finally:
        _destroy_window(win2)  # this second window was leaking for the session


def test_project_saves_and_restores_open_tabs(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    # Open a couple of menu tabs (the workspace to capture).
    window._open_menu_tab("Time series")
    window._open_menu_tab("Driver explorer")
    open_labels = {t._menu_label for t in window._menu_tab_list}
    assert {"Time series", "Driver explorer"} <= open_labels

    folder = tmp_path / "Proj.diive"
    assert window._write_project(folder, "Proj")

    # Close everything, then reopening the project must restore the tabs.
    window._close_all_menu_tabs()
    assert window._menu_tab_list == []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(folder)))
    window._open_project()
    window._wait_for_io()  # the read runs on the worker thread
    QApplication.processEvents()

    restored = {t._menu_label for t in window._menu_tab_list}
    assert {"Time series", "Driver explorer"} <= restored
    # Always-on tabs are never duplicated by the restore.
    assert _tabs(window)[:2] == ["Overview", "Log"]


def test_project_restores_tab_saved_under_old_label(window):
    # Projects saved before the rename store the old menu label.
    window._close_all_menu_tabs()
    window._restore_tabs([{"label": "Flux processing chain"}])
    assert [t._menu_label for t in window._menu_tab_list] == ["Flux post-processing chain"]


def test_project_restores_per_tab_state(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    # Driver explorer with non-default settings.
    window._open_menu_tab("Driver explorer")
    drv = window._menu_tab_list[-1]
    target = str(window._data.select_dtypes("number").columns[0])
    drv.method.setCurrentText("Spearman")
    drv.max_lag.setValue(5)
    drv._on_select(target)
    # A time-series plot showing two specific variables + a non-default setting.
    window._open_menu_tab("Time series")
    ts = window._menu_tab_list[-1]
    cols = [str(c) for c in window._data.columns][:2]
    ts._on_selected(cols[0], False)
    ts._on_selected(cols[1], True)
    ts.settings.linewidth.setValue(4.5)
    ts.settings.fmt_title.setText("My plot")
    # Overview focused on a specific variable; the Time series tab is active.
    ovar = str(window._data.columns[3])
    window._tabs[0]._on_select(ovar)
    window._tabwidget.setCurrentWidget(ts.widget())
    QApplication.processEvents()

    folder = tmp_path / "P.diive"
    window._write_project(folder, "P")
    window._close_all_menu_tabs()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(folder)))
    window._open_project()
    window._wait_for_io()  # the read runs on the worker thread
    QApplication.processEvents()

    drv2 = next(t for t in window._menu_tab_list if t._menu_label == "Driver explorer")
    assert drv2._target == target
    assert drv2.method.currentText() == "Spearman"
    assert drv2.max_lag.value() == 5
    ts2 = next(t for t in window._menu_tab_list if t._menu_label == "Time series")
    assert ts2._panels == cols  # the two selected variables came back
    assert ts2.settings.linewidth.value() == 4.5  # settings restored too
    assert ts2.settings.fmt_title.text() == "My plot"
    assert window._tabs[0]._current == ovar  # Overview selection restored
    # The previously-active tab regains focus (not just landing on Overview).
    cur = window._tabwidget.currentIndex()
    assert window._tabwidget.tabText(cur) == "Time series 1"


def test_project_open_renders_the_overview_once(window, tmp_path, monkeypatch):
    """Opening a project renders the Overview once, events included.

    Announcing the project's events used to run this window's own handler,
    which rendered the Overview synchronously; that draw flushed the render the
    data push had queued, and the next push queued a third.
    """
    from diive.events import Event
    from diive.gui import events
    from diive.gui.tabs.overview import OverviewTab

    events.manager.add(Event("Proj", window._full_data.index.min()))
    events.manager.set_visible(False)
    folder = tmp_path / "P.diive"
    assert window._write_project(folder, "P")
    events.manager.set_visible(True)
    for _ in range(3):
        QApplication.processEvents()  # drain renders the edits above queued

    renders = []
    real_render = OverviewTab._render_figure

    def counting_render(self, *args, **kwargs):
        renders.append(args[1])
        return real_render(self, *args, **kwargs)

    monkeypatch.setattr(OverviewTab, "_render_figure", counting_render)
    assert window._load_project_folder(folder)
    for _ in range(3):
        QApplication.processEvents()

    assert len(renders) == 1
    assert "EVENT_Proj" in window._full_data.columns
    assert not window._show_events_act.isChecked()  # the project's visibility
    events.manager.clear()


def test_project_save_runs_on_the_worker_and_blocks_reentry(window, tmp_path, monkeypatch):
    """Ctrl+S writes on the worker thread; the load/save menu entries stay
    disabled until the GUI thread has handled the result, and the file holds
    the state from the moment Save was chosen."""
    from diive.core.io import project as projmod
    from diive.gui import metadata_store

    gate = threading.Event()
    saved = []
    real_save = projmod.save_project

    def gated_save(folder, project):
        assert threading.current_thread() is not threading.main_thread()
        gate.wait(10)
        saved.append(project)
        return real_save(folder, project)

    monkeypatch.setattr(projmod, "save_project", gated_save)
    folder = tmp_path / "P.diive"
    window._project_dir, window._project_name = folder, "P"
    var = str(window._data.columns[0])

    window._save_project()
    try:
        assert window._io.is_running
        assert window._io_actions and not any(a.isEnabled() for a in window._io_actions)
        assert not window._run_io("again", lambda: None, (), print, print)
        metadata_store.manager.add_user_tag(var, "late")  # an edit after Save
    finally:
        gate.set()
    window._wait_for_io()

    assert all(a.isEnabled() for a in window._io_actions)
    assert projmod.is_project(folder)
    assert "late" not in saved[0].metadata.get(var).tags
    assert "late" in metadata_store.manager.store.get(var).tags


def test_save_project_as_adopts_the_folder_once_written(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from diive.gui.widgets import save_project_dialog

    class _Dialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def values(self):
            return "Saved", str(tmp_path)

    monkeypatch.setattr(save_project_dialog, "SaveProjectDialog", _Dialog)
    window._save_project_as()
    assert window._project_dir is None  # not before the write has landed
    window._wait_for_io()
    assert window._project_dir == tmp_path / "Saved.diive"
    assert window._project_name == "Saved"
    assert window._last_project == str(tmp_path / "Saved.diive")


def test_open_project_failure_keeps_the_current_data(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from diive.core.io import project as projmod

    folder = tmp_path / "Broken.diive"
    folder.mkdir()
    (folder / projmod.MARKER_FILE).write_text("{}", encoding="utf-8")
    (folder / projmod.MANIFEST_FILE).write_text("not json", encoding="utf-8")
    errors = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: errors.append(a[1])))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(folder)))
    before = window._full_data

    window._open_project()
    window._wait_for_io()

    assert errors == ["Open failed"]
    assert window._full_data is before
    assert window._project_dir is None
    assert all(a.isEnabled() for a in window._io_actions)


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_export_writes_on_the_worker(window, tmp_path, monkeypatch, suffix):
    from PySide6.QtWidgets import QFileDialog

    out = tmp_path / f"data{suffix}"
    selected = "CSV (*.csv)" if suffix == ".csv" else "Parquet (*.parquet)"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(out), selected)))
    window._save_file()
    assert window._io.is_running  # the write is off the GUI thread
    window._wait_for_io()

    if suffix == ".csv":
        back = pd.read_csv(out, index_col=0)
    else:
        back = pd.read_parquet(out)
    assert back.index.name == window._data.index.name
    assert len(back) == len(window._data)
    assert [str(c) for c in back.columns] == [str(c) for c in window._data.columns]


def test_initial_load_reads_in_the_background(window, tmp_path):
    """The launch's first load reads on the worker (the splash keeps spinning)
    and calls back once the data is shown; for the example and a last project."""
    from diive.gui.app import MainWindow

    window._write_project(tmp_path / "Proj.diive", "Proj")
    for config, expect_project in (({}, None),
                                   ({"last_project": str(tmp_path / "Proj.diive")}, "Proj")):
        win = MainWindow(config=config, autoload=False)
        try:
            finished = []
            win._initial_load(on_finished=lambda: finished.append(win._data is not None))
            assert win._data is None and win._io.is_running
            win._wait_for_io()
            assert finished == [True]
            assert win._project_name == expect_project
        finally:
            _destroy_window(win)


def test_open_data_preview_reads_only_the_first_rows(app, monkeypatch, tmp_path):
    """The parquet preview reads the first record batch, not the whole file,
    and releases the file afterwards (an open handle locks it on Windows)."""
    from PySide6.QtWidgets import QDialogButtonBox

    from diive.gui.widgets import open_data_dialog as odd

    index = pd.date_range("2021-01-01 00:30", periods=1000, freq="30min",
                          name="TIMESTAMP_END")
    path = tmp_path / "data.parquet"
    pd.DataFrame({"A": range(1000)}, index=index).to_parquet(path, row_group_size=100)
    full_reads = []
    monkeypatch.setattr(odd.dv, "load_parquet", lambda **k: full_reads.append(k))

    dlg = odd.OpenDataDialog()
    try:
        dlg._paths = [str(path)]
        dlg.ft_combo.setCurrentIndex(dlg.ft_combo.findData(odd._PARQUET_CHOICE))

        assert full_reads == []
        assert dlg.preview.rowCount() == odd._PREVIEW_ROWS
        assert dlg.preview.horizontalHeaderItem(0).text() == "TIMESTAMP_END"
        assert dlg.preview.item(0, 1).text() == "0"
        assert dlg.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
        path.unlink()  # not held open by the preview
    finally:
        shiboken6.delete(dlg)


def test_metadata_namespace_migrates_legacy_flat_config():
    from diive.gui.app import _namespace_metadata
    # Legacy flat {name: [tags]} migrates under the first dataset key.
    out = _namespace_metadata({"NEE": ["favorite"]}, "site_x")
    assert out == {"site_x": {"tags": {"NEE": ["favorite"]}, "descriptions": {}}}
    # An already-namespaced blob passes through unchanged.
    ns = {"site_x": {"tags": {"NEE": ["favorite"]}, "descriptions": {}}}
    assert _namespace_metadata(ns, "other") == ns


def test_metadata_explorer_note_capped_at_50_words(window):
    from diive.gui import metadata_store

    window._open_menu_tab("Metadata explorer")
    tab = window._menu_tab_list[-1]
    var = str(window._data.columns[0])
    tab._select(var)
    QApplication.processEvents()

    assert not tab._desc_save.isEnabled()      # nothing to save on a fresh view
    long_note = " ".join(f"word{i}" for i in range(70))
    tab._desc_edit.setPlainText(long_note)
    assert tab._desc_save.isEnabled()          # editing re-enables it
    tab._save_description()  # what the "Save note" button does
    QApplication.processEvents()

    stored = metadata_store.manager.store.get(var).description
    assert len(stored.split()) == 50           # capped
    assert tab._desc_edit.toPlainText() == stored  # editor reflects truncation
    # Saved: button greys out and confirms; editing it again reactivates it.
    assert not tab._desc_save.isEnabled()
    assert tab._desc_save.text() == "Saved ✓"
    tab._desc_edit.setPlainText("changed again")
    assert tab._desc_save.isEnabled()
    assert tab._desc_save.text() == "Save note"

    # Switching variables flushes the note (no data loss without an explicit save).
    other = str(window._data.columns[1])
    tab._desc_edit.setPlainText("a short pending note")
    tab._select(other)
    QApplication.processEvents()
    assert metadata_store.manager.store.get(var).description == "a short pending note"


def test_localsd_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Local SD filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    # Run the worker directly (synchronous) instead of the background thread.
    series = window._data[var]
    tab._worker(series, dict(n_sd=7, winsize=480, constant_sd=False), True)
    QApplication.processEvents()
    cleaned, flag = f"{var}_LOCALSD", f"FLAG_{var}_OUTLIER_LOCALSD_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]

    n_before = window._data.shape[1]
    tab._add()  # what "Add cleaned + flag to dataset" does
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_absolutelimits_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Absolute limits filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    # Run the worker directly (synchronous) instead of the background thread.
    series = window._data[var]
    # Limits inside the data range so a few points fall outside and get flagged.
    lo, hi = float(series.quantile(0.01)), float(series.quantile(0.99))
    tab._worker(series, dict(minval=lo, maxval=hi), True)
    QApplication.processEvents()
    cleaned, flag = f"{var}_ABSLIM", f"FLAG_{var}_OUTLIER_ABSLIM_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]
    assert (window._data is not None) and (tab._result_df[flag] == 2).any()

    n_before = window._data.shape[1]
    tab._add()  # what "Add cleaned + flag to dataset" does
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_outlier_tab_discards_result_when_dataset_changed_midrun(window):
    """Detection runs off-thread, so the dataset can change before it finishes.
    The completion slot must then adopt nothing instead of indexing the new frame
    with the old variable (KeyError) or drawing a re-indexed series against this
    run's flag/cleaned arrays."""
    window._open_menu_tab("Absolute limits filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    series = window._data[var]
    lo, hi = float(series.quantile(0.01)), float(series.quantile(0.99))
    # Compute the result the worker thread would deliver, then change the dataset
    # underneath the tab before handing it over — the mid-run race, deterministically.
    payload = tab._compute_payload(series, dict(minval=lo, maxval=hi), True)

    # Drain the per-iteration progress events the synchronous compute queued; in
    # the app the event loop does that while the worker thread runs.
    QApplication.processEvents()

    # (a) the target is gone (renamed, deleted, or absent from a new dataset).
    tab.on_data_loaded(window._data.drop(columns=[var]))
    tab._on_done(payload)  # must not raise
    QApplication.processEvents()
    assert tab._result_df is None
    assert not tab.add_btn.isEnabled()
    assert tab.run_btn.isEnabled()             # the tab stays usable
    assert "discarded" in tab.status.text()

    # (b) the target is still there but the record was narrowed (date-range
    # subselection): the result belongs to the full record, so adopting it would
    # draw — and let "Add" merge — columns that no longer line up with the frame.
    tab.on_data_loaded(window._data.iloc[:len(window._data) // 2])
    tab._on_done(payload)
    QApplication.processEvents()
    assert tab._result_df is None
    assert not tab.add_btn.isEnabled()
    assert "discarded" in tab.status.text()
    # Nothing was stored, so the limit-lines toggle has nothing to re-render.
    tab.limits_cb.setChecked(True)  # what ticking "Show limit lines" does
    QApplication.processEvents()
    assert tab._last_payload is None

    # The unchanged dataset is still accepted (the guard is not a blanket refusal).
    tab.on_data_loaded(window._data)
    tab._select(var)
    tab._on_done(payload)
    QApplication.processEvents()
    assert tab._result_df is not None
    assert tab.add_btn.isEnabled()

    # The stored result goes stale the same way once it is accepted: extending the
    # record ("Add to current" appends new periods) leaves this run's flag shorter
    # than the frame, so re-rendering it would index with an unalignable mask.
    assert tab._last_payload is not None
    idx = window._data.index
    extended = window._data.reindex(idx.union(
        pd.date_range(idx[-1], periods=3, freq=idx[-1] - idx[-2])))
    tab.on_data_loaded(extended)
    # Called directly, not via the checkbox: an exception raised inside a slot Qt
    # invokes is swallowed by the signal machinery, so the toggle would look fine.
    tab._rerender_last()  # what toggling "Show limit lines" triggers
    QApplication.processEvents()


def test_worker_runner_reports_running_until_result_is_handled(app):
    """Tabs use `is_running` as their re-entry guard, so it must stay True until
    the GUI thread has *handled* the result — not merely until the worker thread
    finished. Clearing it before the (queued) emit left a window in which a
    second run could start and interleave its result with the first."""
    import threading

    from diive.gui.widgets.worker import WorkerRunner

    runner = WorkerRunner()
    seen, failed = [], []
    # Record what `is_running` reads *inside* the handler: it must be clear by
    # then, so a done handler may start the next run.
    runner.done.connect(lambda payload: seen.append((payload, runner.is_running)))
    runner.failed.connect(failed.append)

    # Run the worker-thread body on its own thread and join it: everything that
    # thread does has then happened, with no sleep and no race.
    runner._running = True  # what `run()` sets before spawning the thread
    worker = threading.Thread(target=runner._work, args=(lambda: "payload", (), {}))
    worker.start()
    worker.join()
    assert seen == []                # the result is queued, not yet delivered
    assert runner.is_running         # ... so the job still counts as in flight
    assert runner.run(lambda: "second") is False   # the guard holds
    QApplication.processEvents()
    assert seen == [("payload", False)]
    assert not runner.is_running

    # A failure with no message must not leave a bare "Failed: " in a status line.
    def _raise_bare():
        raise TimeoutError()

    runner._running = True
    worker = threading.Thread(target=runner._work, args=(_raise_bare, (), {}))
    worker.start()
    worker.join()
    assert runner.is_running
    QApplication.processEvents()
    assert failed == ["TimeoutError"]
    assert not runner.is_running


def test_latest_runner_delivers_only_the_newest_request(app):
    """A burst of requests while a job runs must leave one queued job (the
    last), and only that job's outcome may be delivered; `cancel` discards a
    running job's result but still reports the runner as settled."""
    from diive.gui.widgets.worker import LatestRunner

    gate = threading.Event()
    ran = []

    def job(name, block=False):
        ran.append(name)
        if block:
            gate.wait(30)
        return name

    runner = LatestRunner()
    done, failed, settled = [], [], []
    runner.done.connect(done.append)
    runner.failed.connect(failed.append)
    runner.settled.connect(lambda: settled.append(True))

    def wait_idle():
        deadline = time.monotonic() + 30
        while runner.is_busy and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.005)
        assert not runner.is_busy

    runner.submit(job, "first", block=True)
    runner.submit(job, "second")
    runner.submit(job, "third")
    assert runner.is_busy
    gate.set()
    wait_idle()
    assert ran == ["first", "third"]  # "second" was replaced before it ran
    assert done == ["third"]           # "first" finished, but was stale
    assert failed == [] and len(settled) == 1

    # Cancelled while running: no result, but the owner still hears `settled`.
    gate.clear()
    done.clear()
    settled.clear()
    runner.submit(job, "cancelled", block=True)
    runner.cancel()
    gate.set()
    wait_idle()
    assert done == [] and len(settled) == 1

    # A failure of the newest request goes to `failed`.
    def boom():
        raise ValueError("bad input")

    runner.submit(boom)
    wait_idle()
    assert failed == ["bad input"]


def test_outlier_compute_payload_writes_no_tab_state(window):
    """`_compute_payload` runs on the worker thread, so it must not write tab
    state: the daytime mask reaches the tab through the progress signal (which Qt
    marshals to the GUI thread), never by assignment from the worker."""
    window._open_menu_tab("Absolute limits filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    series = window._data[var]
    lo, hi = float(series.quantile(0.01)), float(series.quantile(0.99))
    kwargs = dict(separate_day_night=True, minval_daytime=lo, maxval_daytime=hi,
                  minval_nighttime=lo, maxval_nighttime=hi,
                  lat=46.8, lon=9.8, utc_offset=1)

    tab._live_is_daytime = None
    # Signals blocked = the worker thread in isolation (in the app its emissions
    # are queued to the GUI thread, so they land later, not during the compute).
    tab._sig.blockSignals(True)
    try:
        payload = tab._compute_payload(series, kwargs, False, True)
    finally:
        tab._sig.blockSignals(False)
    assert payload["is_daytime"] is not None       # the mask was computed
    assert tab._live_is_daytime is None            # but not written from the worker

    # It arrives with every progress emission and is stored on the GUI thread.
    mask = payload["is_daytime"]
    tab._on_progress(1, 5, payload["cleaned"], None, mask)
    assert tab._live_is_daytime is mask


def test_trimlow_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Trim-low filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    # Default mode trims the whole series with NO coordinates (day/night is opt-in).
    series = window._data[var]
    # Lower limit above the data minimum so some low values are trimmed (plus an
    # equal number of the highest values, by the symmetric-trim rule).
    ll = float(series.quantile(0.05))
    tab._worker(series, dict(lower_limit=ll, trim_daytime=False,
                             trim_nighttime=False), True)
    QApplication.processEvents()
    cleaned, flag = f"{var}_TRIMLOW", f"FLAG_{var}_OUTLIER_TRIMLOW_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]
    assert (tab._result_df[flag] == 2).any()

    n_before = window._data.shape[1]
    tab._add()  # what "Add cleaned + flag to dataset" does
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_trimlow_outlier_tab_daynight_split(window):
    """Opting into a day/night split passes coordinates and screens that period."""
    window._open_menu_tab("Trim-low filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    series = window._data[var]
    ll = float(series.quantile(0.05))
    tab._worker(series, dict(lower_limit=ll, trim_daytime=True, trim_nighttime=True,
                             lat=46.8, lon=9.8, utc_offset=1), True)
    QApplication.processEvents()
    flag = f"FLAG_{var}_OUTLIER_TRIMLOW_TEST"
    assert (tab._result_df[flag] == 2).any()
    assert set(tab._result_df[flag].dropna().unique()) <= {0, 2}


def test_zscore_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Z-score filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    # Run the worker directly (synchronous) instead of the background thread.
    series = window._data[var]
    tab._worker(series, dict(thres_zscore=4.0), True)
    QApplication.processEvents()
    cleaned, flag = f"{var}_ZSCORE", f"FLAG_{var}_OUTLIER_ZSCORE_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]

    n_before = window._data.shape[1]
    tab._add()  # what "Add cleaned + flag to dataset" does
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_zscorerolling_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Z-score (rolling) filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    series = window._data[var]
    tab._worker(series, dict(thres_zscore=4.0, winsize=480), True)
    QApplication.processEvents()
    cleaned, flag = f"{var}_ZSCOREROLLING", f"FLAG_{var}_OUTLIER_ZSCOREROLLING_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]

    n_before = window._data.shape[1]
    tab._add()
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_zscoreincrements_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Z-score (increments) filter")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    series = window._data[var]
    tab._worker(series, dict(thres_zscore=4.0), True)
    QApplication.processEvents()
    cleaned, flag = f"{var}_ZSCOREINCREMENTS", f"FLAG_{var}_OUTLIER_INCRZ_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]

    n_before = window._data.shape[1]
    tab._add()
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_manualremoval_outlier_tab_keeps_original_cleaned_flag(window):
    window._open_menu_tab("Manual removal")
    tab = window._menu_tab_list[-1]
    var = "Tair_f"
    tab._select(var)
    series = window._data[var]
    # Exercise the text-box parsing: a single timestamp, a whole-day bare date,
    # and a 'start to end' range -> the library's remove_dates list.
    single = series.index[10].strftime("%Y-%m-%d %H:%M:%S")
    day = series.index[0].strftime("%Y-%m-%d")
    rng = (f"{series.index[100].strftime('%Y-%m-%d %H:%M:%S')} to "
           f"{series.index[120].strftime('%Y-%m-%d %H:%M:%S')}")
    tab.dates_edit.setPlainText(f"{single}\n{day}\n{rng}")
    kwargs = tab._current_kwargs()
    assert any(isinstance(e, list) for e in kwargs["remove_dates"])  # range parsed
    tab._worker(series, kwargs, False)
    QApplication.processEvents()
    cleaned, flag = f"{var}_MANUAL", f"FLAG_{var}_OUTLIER_MANUAL_TEST"
    assert list(tab._result_df.columns) == [cleaned, flag]
    assert (tab._result_df[flag] == 2).sum() > 0  # records were flagged

    n_before = window._data.shape[1]
    tab._add()
    QApplication.processEvents()
    cols = [str(c) for c in window._data.columns]
    assert var in cols                 # original kept, untouched
    assert cleaned in cols and flag in cols
    assert window._data.shape[1] == n_before + 2
    assert set(window._data[flag].dropna().unique()) <= {0, 2}


def test_overview_and_log_not_pinnable(window):
    overview, log = window._tabs[0], window._tabs[1]
    window._toggle_pin(overview)
    window._toggle_pin(log)
    assert overview not in window._pinned
    assert log not in window._pinned


def test_live_theme_edit(window):
    from diive.gui import theme
    from diive.gui.widgets.variable_delegate import _pill_for
    theme.manager.pills["GPP"][1] = "#000000"
    theme.manager.list_width = 333
    theme.manager.apply()
    QApplication.processEvents()
    assert _pill_for("GPP_CUT_REF_f")[1].name() == "#000000"
    # `apply()` must reach the live app, not just the theme dict: the edited
    # token lands in the app-wide stylesheet and the shared variable list picks
    # up the new width through `changed`. Without these the test passed with no
    # window at all -- `_pill_for` only reads `theme.manager.pills`.
    assert window._tabs[0].varpanel.width() == 333
    theme.manager.tokens["ACCENT"] = "#010203"
    theme.manager.apply()
    assert "#010203" in QApplication.instance().styleSheet()
    theme.manager.reset(silent=False)
    QApplication.processEvents()
    assert _pill_for("GPP_CUT_REF_f")[1].name() != "#000000"
    assert "#010203" not in QApplication.instance().styleSheet()
    assert window._tabs[0].varpanel.width() == theme.DEFAULT_LIST_WIDTH


def test_save_config_swallows_unserializable_value(tmp_path, monkeypatch):
    """Preferences are best-effort: a value some producer put in the blob that
    `json.dumps` can't encode raised `TypeError` straight out of `closeEvent`."""
    from diive.gui import config

    target = tmp_path / "gui_settings.json"
    monkeypatch.setattr(config, "config_file", lambda: target)

    config.save_config({"a": 1})                       # a good save first
    config.save_config({"theme": {"token": object()}})  # must not raise
    # The unwritable blob left the previous file alone, and saving still works.
    assert config.load_config() == {"a": 1}
    config.save_config({"a": 2})
    assert config.load_config() == {"a": 2}


def test_theme_persistence_roundtrip():
    from diive.gui import theme
    theme.manager.reset(silent=True)
    theme.manager.pills["GPP"][1] = "#abcdef"
    theme.manager.list_width = 321
    data = theme.manager.as_dict()
    theme.manager.reset(silent=True)
    theme.manager.load_dict(data)
    assert theme.manager.pills["GPP"][1] == "#abcdef"
    assert theme.manager.list_width == 321
    theme.manager.reset(silent=True)


def test_studio_look_defaults(app):
    # The GUI ships a single Studio look: uppercase tracked labels and the
    # canvas/ink/radius structural tokens build_qss reads.
    from diive.gui import theme
    theme.manager.reset(silent=True)
    assert theme.manager.typography["uppercase"] is True
    for key in ("CANVAS", "INK", "RADIUS"):
        assert key in theme.manager.tokens
    assert theme.manager.label_text("Open") == "OPEN"
    # No preset machinery remains.
    assert not hasattr(theme.manager, "set_preset")
    assert not hasattr(theme.manager, "chrome")


def test_theme_override_persists_through_roundtrip():
    from diive.gui import theme
    theme.manager.reset(silent=True)
    theme.manager.tokens["ACCENT"] = "#abcdef"  # user tweak on top of Studio
    data = theme.manager.as_dict()
    theme.manager.reset(silent=True)
    theme.manager.load_dict(data)
    assert theme.manager.tokens["ACCENT"] == "#abcdef"  # override survives
    theme.manager.reset(silent=True)


def test_old_classic_config_loads_into_studio():
    from diive.gui import theme
    theme.manager.reset(silent=True)
    # A config saved by the removed Classic look (a "preset" key + classic
    # tokens) must load into Studio: the preset key is ignored and the structural
    # tokens are re-pinned to the Studio defaults, while other overrides survive.
    theme.manager.load_dict(
        {"preset": "Classic", "tokens": {"RADIUS": "6", "ACCENT": "#2196F3"},
         "list_width": 240})
    assert theme.manager.tokens["RADIUS"] == "12"      # structural -> Studio
    assert theme.manager.tokens["ACCENT"] == "#2196F3"  # non-structural kept
    theme.manager.reset(silent=True)


def test_database_menu_hidden_without_db_extra(app, monkeypatch, example_year):
    """Without influxdb-client (the public exe, a plain diive[gui] install) the
    File menu has no Database submenu, and a project that saved a Database tab
    does not reopen it."""
    import diive
    from PySide6.QtWidgets import QToolButton
    from diive.gui import db
    monkeypatch.setattr(diive, "load_exampledata_parquet", lambda: example_year.copy())
    monkeypatch.setattr(db, "influxdb_available", lambda: False)
    from diive.gui.app import MainWindow
    win = MainWindow()
    try:
        win.show()
        QApplication.processEvents()
        file_menu = win._header.findChildren(QToolButton, "headermenu")[0].menu()
        file_items = [a.text() for a in file_menu.actions()]
        assert any("Open" in t for t in file_items)
        assert not any("Database" in t for t in file_items)

        win._restore_tabs([{"label": "Database connection"}])
        assert "Database connection" not in _tabs(win)
    finally:
        _destroy_window(win)


def test_studio_chrome_builds_frameless_with_header(app, monkeypatch, example_year):
    from diive.gui import theme
    import diive
    monkeypatch.setattr(diive, "load_exampledata_parquet", lambda: example_year.copy())
    try:
        from diive.gui.app import MainWindow
        win = MainWindow()
        win.show()
        QApplication.processEvents()
        # Studio shell: a custom header replaces the native menu bar, and the
        # window is frameless. The tab structure is unchanged.
        assert win._header is not None
        assert win.windowFlags() & Qt.WindowType.FramelessWindowHint
        assert _tabs(win) == ["Overview", "Log"]
        # The full menu tree lives as inline dropdown buttons in the header
        # (File/Data/Variables/Plot/Cleaning/Flux/Gap-filling/Analyze/Settings/
        # Help), each with a populated QMenu. Events fold into Data and Database
        # into File, so neither has its own top-level button; Outliers and
        # Corrections are combined into the single "Cleaning" menu.
        from PySide6.QtWidgets import QToolButton
        menu_btns = win._header.findChildren(QToolButton, "headermenu")
        assert len(menu_btns) == 10
        assert all(b.menu() is not None and b.menu().actions() for b in menu_btns)
        # Outliers + Corrections combined into one "Cleaning" menu holding both
        # an outlier tab and a correction tab.
        cleaning = next(b.menu() for b in menu_btns
                        if "CLEANING" in b.text().upper())
        cleaning_items = [a.text() for a in cleaning.actions()]
        assert any("Hampel" in t for t in cleaning_items)
        assert any("nighttime zero offset" in t for t in cleaning_items)
        # Open and Save live inside the File menu (no separate buttons); the
        # Database submenu is folded in there too, when the 'db' extra is installed.
        from diive.gui import db
        file_menu = menu_btns[0].menu()
        file_items = [a.text() for a in file_menu.actions()]
        assert any("Open" in t for t in file_items)
        assert any("Save" in t for t in file_items)
        assert any("Database" in t for t in file_items) == db.influxdb_available()
        # Events fold into the Data menu.
        data_items = [a.text() for a in menu_btns[1].menu().actions()]
        assert any("Events" in t for t in data_items)
    finally:
        _destroy_window(win)
        theme.manager.reset(silent=True)


def test_overview_hero_stats(window):
    overview = window._tabs[0]
    overview._on_select("NEE_CUT_REF_f")
    QApplication.processEvents()
    # All stats live in the hero band (no bottom ribbon). The persistent slots
    # are keyed by label and populated with non-empty values.
    hero = overview.hero
    assert hero._name.text() == "NEE_CUT_REF_f"
    for label in ("STARTDATE", "PERIOD", "NOV", "COVERAGE", "GAPS",
                  "MEAN ± SD", "SUM", "MEDIAN", "P01", "P99", "MAX"):
        assert label in hero._slots
        assert hero._slots[label]._value.text()  # non-empty
    assert not hasattr(overview, "stats_layout")  # bottom ribbon removed


def test_to_diive_format_flattens_and_names():
    df = dv.load_exampledata_parquet()
    out = dv.to_diive_format(df, timestamp_name="TIMESTAMP_MIDDLE")
    assert out.columns.nlevels == 1
    assert out.index.name == "TIMESTAMP_MIDDLE"


def test_to_diive_format_requires_valid_name():
    df = dv.load_exampledata_parquet()
    df.index.name = "something_else"
    with pytest.raises(ValueError):
        dv.to_diive_format(df, timestamp_name=None)


def test_save_parquet_diive_format_roundtrip(tmp_path):
    df = dv.load_exampledata_parquet()
    path = dv.save_parquet(filename="gui_test", data=df, outpath=str(tmp_path),
                           enforce_diive_format=True, timestamp_name="TIMESTAMP_MIDDLE")
    reloaded = dv.load_parquet(filepath=path)
    assert reloaded.index.name in ("TIMESTAMP_MIDDLE", "TIMESTAMP_END")
    assert reloaded.columns.nlevels == 1
    assert reloaded.shape[1] == df.shape[1]


def test_event_creates_flag_column(window):
    from diive.gui import events
    from diive.events import Event
    events.manager.clear()
    start = window._full_data.index.min()
    events.manager.add(Event("Fert1", start + pd.Timedelta("10D"),
                             category="fertilization"))
    events.manager.add(Event("Graze", start + pd.Timedelta("20D"),
                             start + pd.Timedelta("23D"), category="grazing"))
    cols = [c for c in window._full_data.columns if str(c).startswith("EVENT_")]
    assert set(cols) == {"EVENT_Fert1", "EVENT_Graze"}
    assert window._full_data["EVENT_Fert1"].sum() == 1     # instant -> one record
    assert window._full_data["EVENT_Graze"].sum() > 1      # period -> many records
    assert {"EVENT_Fert1", "EVENT_Graze"} <= window._created
    events.manager.clear()


def test_event_removal_drops_only_owned_column(window):
    from diive.gui import events
    from diive.events import Event
    events.manager.clear()
    # A plain EVENT_-named data column not backed by an event must survive.
    window._full_data["EVENT_External"] = 0
    events.manager.add(Event("Mine", window._full_data.index.min()))
    assert "EVENT_Mine" in window._full_data.columns
    events.manager.clear()  # removes only the event-backed column
    assert "EVENT_Mine" not in window._full_data.columns
    assert "EVENT_External" in window._full_data.columns
    window._full_data.drop(columns=["EVENT_External"], inplace=True)


def test_event_visibility_toggle(window):
    from diive.gui import events
    events.manager.set_visible(False)
    assert window._show_events_act.isChecked() is False
    events.manager.set_visible(True)
    assert window._show_events_act.isChecked() is True


def test_events_tab_and_dialog_build(window):
    from diive.gui.tabs.events import EventsTab
    from diive.gui.widgets.add_event_dialog import AddEventDialog
    tab = EventsTab()
    tab.widget()
    tab.on_data_loaded(window._full_data)
    dlg = AddEventDialog(window._full_data.index.min(), window._full_data.index.max())
    ev = dlg.make_event()  # default = instant at data start
    assert not ev.is_range


def test_mds_gapfill_to_code():
    # The MDS codegen renders a runnable FluxMDS(...).run() snippet with the three
    # drivers + tolerances; no feature list and no SHAP reduction (unlike ML).
    from diive.gapfilling.codegen import mds_gapfill_to_code
    code = mds_gapfill_to_code(
        "NEE", "Rg_f", "Tair_f", "VPD_f",
        {"swin_tol": [20, 50], "ta_tol": 2.5, "vpd_tol": 0.5, "avg_min_n_vals": 5})
    assert "dv.gapfilling.FluxMDS(" in code
    assert "flux=target" in code and "swin='Rg_f'" in code
    assert "ta='Tair_f'" in code and "vpd='VPD_f'" in code
    assert "ta_tol=2.5" in code and "model.run()" in code
    assert "reduce_features" not in code  # MDS has none
    assert "_gfMDS" in code


def test_randunc_to_code():
    # The random-uncertainty codegen renders a runnable
    # RandomUncertaintyPAS20(...).run() snippet from the five inputs + VPD unit.
    from diive.flux.lowres.codegen import randunc_to_code
    code = randunc_to_code(
        fluxcol="NEE_CUT_REF_orig", fluxgapfilledcol="NEE_CUT_REF_f",
        tacol="Tair_f", vpdcol="VPD_f", swincol="Rg_f", vpd_in_kpa=False)
    assert "dv.flux.RandomUncertaintyPAS20(" in code
    assert "fluxcol=flux" in code and "fluxgapfilledcol='NEE_CUT_REF_f'" in code
    assert "tacol='Tair_f'" in code and "vpdcol='VPD_f'" in code and "swincol='Rg_f'" in code
    assert "vpd_in_kpa=False" in code and "randunc.run()" in code
    assert "_RANDUNC" in code


def test_mds_quality_breakdown_helper():
    # The library exposes the per-quality-level breakdown (level/count/pct/desc)
    # the GUI plot reads, keeping the level->description map in the library.
    from diive.gapfilling.mds import FluxMDS, mds_quality_description
    df = dv.load_exampledata_parquet()
    df = dv.times.keep_daterange(df, "2022-07-01", "2022-07-31 23:30")
    model = FluxMDS(df=df, flux="NEE_CUT_REF_orig", swin="Rg_f", ta="Tair_f",
                    vpd="VPD_f", verbose=0)
    # The progress callback fires per quality level and reaches done == total.
    progress = []
    model.run(progress_callback=lambda *a: progress.append(a))
    assert progress and progress[-1][0] == progress[-1][1]  # last done == total
    bd = model.quality_breakdown()
    assert list(bd.columns) == ["level", "count", "pct", "description"]
    assert (bd["level"] == 0).any()  # observed row present
    assert int(bd["count"].sum()) == len(df)
    assert mds_quality_description(0) == "measured"
    # Granular flag = method*1000 + time_window (days): 2014 = SWIN-only, 14 d.
    desc = mds_quality_description(2014)
    assert "SWIN only" in desc and "14" in desc

    # The colour/marker-by-quality time series embeds into a supplied axes.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    model.plot_quality_timeseries(ax=ax)
    assert ax.get_lines()  # drew at least one quality series
    plt.close(fig)


def test_random_uncertainty_tab(app, example_year):
    # The random-uncertainty tab builds, auto-seeds the five inputs, runs the
    # PAS20 cascade synchronously and emits a single {flux}_RANDUNC column.
    from PySide6.QtWidgets import QApplication
    from diive.gui.tabs.uncertainty_randunc import RandomUncertaintyTab
    # One month keeps the per-record cascade fast in the test.
    df = dv.times.keep_daterange(example_year, "2021-03-01", "2021-03-31 23:30")
    tab = RandomUncertaintyTab()
    tab.widget()
    tab.on_data_loaded(df)

    # Inputs auto-seed to present columns; the measured flux avoids the _F column.
    picks = tab._picks()
    assert all(v in df.columns for v in picks.values())
    assert picks["flux"] != picks["flux_f"]

    # Copy Python renders a runnable snippet reflecting the current picks.
    code = tab._python_code()
    assert "RandomUncertaintyPAS20(" in code and picks["flux"] in code

    # Drive the worker synchronously: _compute_payload off-thread, then _on_done.
    payload = tab._compute_payload(df[[picks["flux"], picks["flux_f"], picks["ta"],
                                       picks["vpd"], picks["swin"]]].copy(),
                                   picks, tab.vpd_in_kpa.isChecked())
    tab._on_done(payload)
    QApplication.processEvents()
    assert tab._result_df is not None
    assert list(tab._result_df.columns) == [f"{picks['flux']}_RANDUNC"]
    assert tab.add_btn.isEnabled()
    # The preview rendered without a failure message.
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Plot failed" in t.get_text()]
    # Three panels incl. the measured-flux vs uncertainty scatter.
    titles = [a.get_title() for a in tab.canvas.fig.axes]
    assert any("Uncertainty vs flux" in t for t in titles)

    # Config round-trips through save/restore (the input picks + VPD unit).
    tab.vpd_in_kpa.setChecked(False)
    state = tab.save_state()
    tab2 = RandomUncertaintyTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._picks()["flux"] == picks["flux"]
    assert tab2.vpd_in_kpa.isChecked() is False


def test_joint_uncertainty_tab(app, example_year):
    # The joint-uncertainty tab builds, auto-seeds randunc + the 16th/84th USTAR
    # scenarios biased to the randunc flux, runs synchronously and emits a single
    # {base}_JOINTUNC column.
    from PySide6.QtWidgets import QApplication
    from diive.gui.tabs.uncertainty_jointunc import JointUncertaintyTab
    df = dv.times.keep_daterange(example_year, "2021-03-01", "2021-03-31 23:30").copy()
    # Fabricate the RANDUNC column the tab needs (the cascade itself is tested
    # in test_uncertainty.py; here only the joint plumbing matters).
    df["NEE_CUT_REF_RANDUNC"] = 1.5
    tab = JointUncertaintyTab()
    tab.widget()
    tab.on_data_loaded(df)

    # Scenario picks bias to the randunc flux base (NEE, not GPP).
    picks = tab._picks()
    assert all(v in df.columns for v in picks.values())
    assert picks["randunc"] == "NEE_CUT_REF_RANDUNC"
    assert picks["lower"] == "NEE_CUT_16_f" and picks["upper"] == "NEE_CUT_84_f"
    assert tab._divisor() == 2.0

    code = tab._python_code()
    assert "JointUncertaintyPAS20(" in code and "NEE_CUT_16_f" in code

    payload = tab._compute_payload(
        df[[picks["randunc"], picks["lower"], picks["upper"], picks["flux_f"]]].copy(),
        picks, tab._divisor())
    tab._on_done(payload)
    QApplication.processEvents()
    assert tab._result_df is not None
    assert list(tab._result_df.columns) == ["NEE_CUT_REF_JOINTUNC"]
    assert tab.add_btn.isEnabled()
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Plot failed" in t.get_text()]
    titles = [a.get_title() for a in tab.canvas.fig.axes]
    assert any("decomposition" in t.lower() for t in titles)

    # Switching the percentile convention re-picks scenarios + the divisor.
    from diive.flux.lowres.uncertainty import JOINT_DIVISOR_IQR
    tab.divisor_combo.setCurrentIndex(1)
    # `_divisor()` only reads the combo back, so it says nothing about the
    # re-pick handler having run; the moved scenario pick does.
    assert tab._divisor() == JOINT_DIVISOR_IQR
    assert tab._picks()["lower"] != "NEE_CUT_16_f"  # 25th-percentile needle re-picked


def test_restore_controls_reports_missing_combo_entry(app, example_year):
    # A saved combo entry that no longer exists must be reported as unrestored,
    # not silently replaced by whatever the combo happens to show. For the
    # joint-uncertainty divisor that fallback would change the published number
    # (IQR 1.349 -> 1-sigma 2.0).
    from PySide6.QtWidgets import QApplication
    from diive.flux.lowres.uncertainty import JOINT_DIVISOR_1SIGMA
    from diive.gui.tabs.uncertainty_jointunc import JointUncertaintyTab
    from diive.gui.widgets.state_utils import restore_controls
    df = dv.times.keep_daterange(example_year, "2021-03-01", "2021-03-31 23:30").copy()
    df["NEE_CUT_REF_RANDUNC"] = 1.5
    tab = JointUncertaintyTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab.divisor_combo.setCurrentIndex(1)
    state = tab.save_state()
    # Stand in for a project saved before a column rename / a preset relabel:
    # neither saved entry is among the combo's items any more.
    state["controls"]["randunc"] = "NEE_RENAMED_RANDUNC"
    state["controls"]["divisor_combo"] = "Energy flux LE/H (old label)"

    tab2 = JointUncertaintyTab()
    tab2.widget()
    tab2.on_data_loaded(df)
    tab2.restore_state(state)
    QApplication.processEvents()

    # restore_controls reports exactly the keys it could not apply.
    assert set(restore_controls(tab2._controls(), state["controls"])) == {
        "randunc", "divisor_combo"}
    # The tab names them (labels, not raw keys) in its status line.
    txt = tab2.status.text()
    assert "Random uncertainty" in txt and "Scenario percentiles" in txt
    # The divisor did fall back to the 1-sigma preset — hence the warning.
    assert tab2._divisor() == JOINT_DIVISOR_1SIGMA


def test_gapfilling_mds_tab(app, example_year):
    # The MDS tab builds, auto-seeds the three drivers, runs synchronously and
    # emits the *_gfMDS + flag columns; the slimmed Results panel populates.
    from PySide6.QtWidgets import QApplication
    from diive.gui.tabs.gapfilling_mds import MdsGapFillingTab
    df = example_year
    tab = MdsGapFillingTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._set_target("NEE_CUT_REF_orig")

    # Drivers auto-seed to present columns (availability marker ✓).
    drivers = tab._driver_names()
    assert all(v in df.columns for v in drivers.values())
    assert "VPD" in drivers["vpd"].upper() and "TA" in drivers["ta"].upper()

    # The driver combos are drag-drop targets, and the 'Available drivers' list is
    # a draggable search source listing every column except the target.
    from diive.gui.widgets.plot_settings import _DropComboBox
    assert all(isinstance(c, _DropComboBox) for c in tab._combos.values())
    assert all(c.acceptDrops() for c in tab._combos.values())
    assert tab.driver_list.list._draggable
    listed = set(tab.driver_list.names())
    assert "NEE_CUT_REF_orig" not in listed
    assert {"Rg_f", "Tair_f", "VPD_f"} <= listed
    # Dropping a variable name (as a draggable list emits it) lands in the combo.
    i = tab._combos["swin"].findText("Rg_f")
    tab._combos["swin"].setCurrentIndex(i)
    assert tab._driver_names()["swin"] == "Rg_f"

    # Reproducible snippet reflects the current target + drivers.
    code = tab._python_code()
    assert "FluxMDS(" in code and "NEE_CUT_REF_orig" in code

    # Pin the drivers and run the worker synchronously (the runner forwards to
    # _on_done; calling _compute_payload + _on_done directly keeps it off-thread).
    swin, ta, vpd = "Rg_f", "Tair_f", "VPD_f"
    work = df[["NEE_CUT_REF_orig", swin, ta, vpd]].copy()
    payload = tab._compute_payload(work, "NEE_CUT_REF_orig", swin, ta, vpd,
                                   tab._method_kwargs())
    tab._on_done(payload)
    QApplication.processEvents()
    assert tab._result_df is not None
    assert "NEE_CUT_REF_orig_gfMDS" in tab._result_df.columns
    assert "FLAG_NEE_CUT_REF_orig_gfMDS_ISFILLED" in tab._result_df.columns
    assert tab.add_btn.isEnabled()
    # Heatmaps + results panel rendered without a failure message.
    assert not [t for a in tab.canvas.fig.axes for t in a.texts
                if "Plot failed" in t.get_text()]

    # A wheel over a results-panel plot must scroll the dashboard: every embedded
    # canvas resolves the enclosing scroll area so it can forward wheel events.
    from diive.gui.widgets.mpl_canvas import MplCanvas
    panel_canvases = tab.results_panel.findChildren(MplCanvas)
    assert panel_canvases
    assert all(c._enclosing_scroll_area() is tab.results_panel for c in panel_canvases)

    # Config round-trips through save/restore (target + drivers + tolerances).
    tab.vpd_tol.setValue(0.8)
    state = tab.save_state()
    tab2 = MdsGapFillingTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._target == "NEE_CUT_REF_orig"
    assert tab2.vpd_tol.value() == 0.8


def test_gapfilling_mds_tab_driver_qc(app, example_year):
    # Optional per-driver QC flags: "(none)" by default (run and script unchanged);
    # a picked flag column reaches FluxMDS, changes the fill, shows up in Copy
    # Python and round-trips through save/restore. Old projects restore to none.
    from diive.gui.tabs.gapfilling_mds import MdsGapFillingTab
    from diive.gui.widgets.column_picker import NONE_ITEM
    df = example_year.loc["2021-05":"2021-07"].copy()
    # The example drivers are nearly gap-free: mark June TA as gap-filled so the
    # QC rule removes those records from the similar samples.
    flag = pd.Series(0.0, index=df.index)
    flag.loc["2021-06"] = 1.0
    df["FLAG_Tair_f_ISFILLED"] = flag
    target = "NEE_CUT_REF_orig"
    tab = MdsGapFillingTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._set_target(target)
    for key, col in (("swin", "Rg_f"), ("ta", "Tair_f"), ("vpd", "VPD_f")):
        tab._combos[key].setCurrentText(col)

    # Default: no QC anywhere, nothing extra in the kwargs or the script.
    assert all(c.currentText() == NONE_ITEM for c in tab._qc_combos.values())
    assert not any(k.endswith("_qc") for k in tab._method_kwargs())
    assert "_qc=" not in tab._python_code()
    # The chosen driver's flag column is offered right after "(none)".
    assert tab._qc_combos["ta"].itemText(1) == "FLAG_Tair_f_ISFILLED"

    tab._qc_combos["ta"].setCurrentText("FLAG_Tair_f_ISFILLED")
    kwargs = tab._method_kwargs()
    assert kwargs["ta_qc"] == "FLAG_Tair_f_ISFILLED"
    assert "swin_qc" not in kwargs and "vpd_qc" not in kwargs
    code = tab._python_code()
    compile(code, "<gen>", "exec")
    assert "ta_qc='FLAG_Tair_f_ISFILLED'," in code
    assert "Driver QC: TA=FLAG_Tair_f_ISFILLED" in tab.status.text()

    # _run hands the flag column to the worker together with the drivers.
    calls = []
    tab._runner.run = lambda fn, *args: calls.append(args)
    tab._run()
    assert calls
    work, _, _, _, _, run_kwargs = calls[0]
    assert "FLAG_Tair_f_ISFILLED" in work.columns
    assert run_kwargs["ta_qc"] == "FLAG_Tair_f_ISFILLED"
    tab._set_running(False)
    tab.progress.finish()

    payload = tab._compute_payload(*calls[0])
    model = payload[3]
    assert model.ta_qc == "FLAG_Tair_f_ISFILLED"
    base = tab._compute_payload(work, target, "Rg_f", "Tair_f", "VPD_f",
                                {k: v for k, v in run_kwargs.items() if k != "ta_qc"})
    assert base[3].ta_qc is None
    # Same gaps filled, different values: June TA no longer serves as a sample.
    assert payload[2].notna().sum() == base[2].notna().sum()
    assert (payload[2] - base[2]).abs().max() > 0
    tab._on_done(payload)
    QApplication.processEvents()
    assert tab._result_df is not None

    # Save/restore round-trips the pick; an older project without the key -> none.
    state = tab.save_state()
    assert state["controls"]["ta_qc"] == "FLAG_Tair_f_ISFILLED"
    tab2 = MdsGapFillingTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._qc_combos["ta"].currentText() == "FLAG_Tair_f_ISFILLED"
    assert tab2._method_kwargs()["ta_qc"] == "FLAG_Tair_f_ISFILLED"
    old = {"target": state["target"],
           "controls": {k: v for k, v in state["controls"].items()
                        if not k.endswith("_qc")}}
    tab2.restore_state(old)
    assert tab2._qc_combos["ta"].currentText() == NONE_ITEM
    assert "ta_qc" not in tab2._method_kwargs()
    # A reload without the flag column drops the pick back to none.
    tab._qc_combos["ta"].setCurrentText("FLAG_Tair_f_ISFILLED")
    tab.on_data_loaded(df.drop(columns="FLAG_Tair_f_ISFILLED"))
    assert tab._qc_combos["ta"].currentText() == NONE_ITEM


def test_gapfilling_mds_tab_mode(app, example_year):
    # MDS mode combo: 'diive' (Vekuri 2023 mean) by default, reaching FluxMDS and
    # Copy Python; 'ONEFlux' gives mode 'oneflux' and other fills. Old projects
    # with the 'sym_mean' checkbox restore False -> 'oneflux', True -> 'diive'.
    from PySide6.QtWidgets import QApplication, QTableWidget
    from diive.gui.tabs.gapfilling_mds import MdsGapFillingTab
    df = example_year.loc["2021-06":"2021-06"].copy()
    target = "NEE_CUT_REF_orig"
    tab = MdsGapFillingTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._set_target(target)
    for key, col in (("swin", "Rg_f"), ("ta", "Tair_f"), ("vpd", "VPD_f")):
        tab._combos[key].setCurrentText(col)

    assert tab.mode.currentText() == "diive (Vekuri 2023 mean)"
    assert tab._method_kwargs()["mode"] == "diive"
    assert "sym_mean" not in tab._method_kwargs()
    code = tab._python_code()
    compile(code, "<gen>", "exec")
    assert "mode='diive'," in code

    work = df[[target, "Rg_f", "Tair_f", "VPD_f"]].copy()
    diive_payload = tab._compute_payload(work, target, "Rg_f", "Tair_f", "VPD_f",
                                         tab._method_kwargs())
    assert diive_payload[3].mode == "diive"
    tab._on_done(diive_payload)
    QApplication.processEvents()
    # The Results configuration table lists the mode.
    cells = {(t.item(r, 0).text(), t.item(r, 1).text())
             for t in tab.results_panel.findChildren(QTableWidget)
             if t.columnCount() == 2
             for r in range(t.rowCount()) if t.item(r, 0) and t.item(r, 1)}
    assert ("mode", "diive") in cells

    tab.mode.setCurrentText("ONEFlux (bit for bit)")
    assert tab._method_kwargs()["mode"] == "oneflux"
    assert "mode='oneflux'," in tab._python_code()
    oneflux_payload = tab._compute_payload(work, target, "Rg_f", "Tair_f", "VPD_f",
                                           tab._method_kwargs())
    assert oneflux_payload[3].mode == "oneflux"
    # Same gaps filled, different daytime values.
    assert oneflux_payload[2].notna().sum() == diive_payload[2].notna().sum()
    assert (oneflux_payload[2] - diive_payload[2]).abs().max() > 0

    tab.mode.setCurrentText("REddyProc")
    assert tab._method_kwargs()["mode"] == "reddyproc"
    assert "mode='reddyproc'," in tab._python_code()
    reddyproc_payload = tab._compute_payload(work, target, "Rg_f", "Tair_f", "VPD_f",
                                             tab._method_kwargs())
    assert reddyproc_payload[3].mode == "reddyproc"
    # REddyProc's wider look-up windows move some fills (no gap here is > 60 days).
    assert reddyproc_payload[2].notna().sum() == oneflux_payload[2].notna().sum()
    assert (reddyproc_payload[2] - oneflux_payload[2]).abs().max() > 0
    tab.mode.setCurrentText("ONEFlux (bit for bit)")

    # Save/restore stores the mode value (not the label) and round-trips it.
    state = tab.save_state()
    assert state["controls"]["mode"] == "oneflux"
    tab2 = MdsGapFillingTab(); tab2.widget(); tab2.on_data_loaded(df)
    assert tab2._method_kwargs()["mode"] == "diive"
    tab2.restore_state(state)
    assert tab2._method_kwargs()["mode"] == "oneflux"

    # Old projects: no 'mode', a 'sym_mean' checkbox value instead.
    old_controls = {k: v for k, v in state["controls"].items() if k != "mode"}
    tab3 = MdsGapFillingTab(); tab3.widget(); tab3.on_data_loaded(df)
    tab3.restore_state({"target": target,
                        "controls": {**old_controls, "sym_mean": False}})
    assert tab3._method_kwargs()["mode"] == "oneflux"
    tab3.restore_state({"target": target,
                        "controls": {**old_controls, "sym_mean": True}})
    assert tab3._method_kwargs()["mode"] == "diive"


def test_gapfilling_mds_tab_fill_long_gaps(app, example_year):
    # 'Fill long gaps' follows the mode (unchecked for ONEFlux, L397), reaches
    # FluxMDS and Copy Python, and a saved choice survives the mode restore.
    import numpy as np
    from diive.gui.tabs.gapfilling_mds import MdsGapFillingTab
    target = "NEE_CUT_REF_orig"
    df = example_year.loc["2021-03":"2021-10", [target, "Rg_f", "Tair_f", "VPD_f"]].copy()
    # A 60-day gap in flux and drivers: the middle is filled with the poorest quality.
    df.loc["2021-06-01":"2021-07-30"] = np.nan
    tab = MdsGapFillingTab()
    tab.widget()
    tab.on_data_loaded(df)
    tab._set_target(target)
    for key, col in (("swin", "Rg_f"), ("ta", "Tair_f"), ("vpd", "VPD_f")):
        tab._combos[key].setCurrentText(col)

    assert tab.fill_long_gaps.isChecked()  # diive mode
    tab.mode.setCurrentText("ONEFlux (bit for bit)")
    assert not tab.fill_long_gaps.isChecked()
    assert tab._method_kwargs()["fill_long_gaps"] is False
    assert "fill_long_gaps=False," in tab._python_code()

    work = df.copy()
    removed = tab._compute_payload(work, target, "Rg_f", "Tair_f", "VPD_f",
                                   tab._method_kwargs())
    mask = removed[3].long_gap_mask_
    assert mask.any()
    assert removed[2][mask].isna().all()
    tab.fill_long_gaps.setChecked(True)
    kept = tab._compute_payload(work, target, "Rg_f", "Tair_f", "VPD_f",
                                tab._method_kwargs())
    assert kept[2][mask].notna().all()
    assert kept[2][~mask].equals(removed[2][~mask])

    # ONEFlux with long gaps filled round-trips, older projects follow the mode.
    state = tab.save_state()
    assert state["controls"]["fill_long_gaps"] is True
    tab2 = MdsGapFillingTab(); tab2.widget(); tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert tab2._method_kwargs()["mode"] == "oneflux"
    assert tab2.fill_long_gaps.isChecked()
    old = {k: v for k, v in state["controls"].items() if k != "fill_long_gaps"}
    tab3 = MdsGapFillingTab(); tab3.widget(); tab3.on_data_loaded(df)
    tab3.restore_state({"target": target, "controls": old})
    assert not tab3.fill_long_gaps.isChecked()


_PART_VARIANTS =(("nighttime", "oneflux", "NT_OF"), ("nighttime", "reddyproc", "NT_RP"),
                  ("daytime", "oneflux", "DT_OF"), ("daytime", "reddyproc", "DT_RP"),
                  ("nighttime", "diive", "NT_DV"), ("daytime", "diive", "DT_DV"))

#: The example columns each partitioning input maps to.
_PART_COLS = {"nee": "NEE_CUT_REF_orig", "nee_f": "NEE_CUT_REF_f", "ta": "Tair_orig",
              "ta_f": "Tair_f", "sw_in": "Rg_orig", "sw_in_f": "Rg_f", "vpd": "VPD_f"}


@pytest.fixture(scope="module")
def partitioning_frames():
    # The nighttime methods need a year to constrain E0, the daytime fits run on
    # one summer month (as in tests/test_partitioning_nee.py).
    df = dv.load_exampledata_parquet()
    year = df.loc[df.index.year == 2017].copy()
    return {"nighttime": year, "daytime": year.loc["2017-06-01":"2017-06-30"].copy()}


def _partitioning_tab(method, mode, df):
    from diive.gui.tabs.partitioning import PartitioningNEETab
    from diive.gui.widgets.partitioning_mode import set_combo_value
    tab = PartitioningNEETab()
    tab.widget()
    tab.on_data_loaded(df)
    set_combo_value(tab.method_combo, method)
    set_combo_value(tab.mode_combo, mode)
    for key, col in _PART_COLS.items():
        tab.picker.combos()[key].setCurrentText(col)
    return tab


def _captured_run(tab):
    """The arguments `_run` hands the worker (the runner is not started)."""
    calls = []
    tab._runner.run = lambda fn, *args: calls.append(args)
    tab._run()
    assert len(calls) == 1, tab.status.text()
    return calls[0]


def test_partitioning_tab_matches_library_for_all_variants(app, partitioning_frames):
    # One tab, two switches: every method/mode gives exactly the library's
    # PartitioningNEE result, shows only the inputs that variant needs, and its
    # Copy Python snippet names method= and mode=, compiles and reproduces it.
    from diive.core.metadata import ATTRS_KEY
    from diive.flux.partitioning import (
        PartitioningNEE,
        partitioning_inputs,
        partitioning_optional_inputs,
    )
    from diive.gui import site

    snap = site.manager.as_dict()
    try:
        site.manager.update(name="CH-DAV", latitude=46.815, longitude=9.855,
                            elevation=1639.0, utc_offset=1)
        columns = {}
        for method, mode, suffix in _PART_VARIANTS:
            df = partitioning_frames[method]
            tab = _partitioning_tab(method, mode, df)
            assert (tab.method, tab.mode) == (method, mode)
            assert tab.hero._chip.text() == suffix

            # Pickers: NEE plus the variant's series inputs and its optional
            # ones (DT_OF's gap-filled NEE, DT_RP's NEE SD).
            needed = partitioning_inputs(method, mode)
            optional = partitioning_optional_inputs(method, mode)
            expected = {"nee", *optional,
                        *(n for n in needed if n not in ("lat", "lon", "utc_offset"))}
            shown = {k for k, row in tab.picker._rows.items()
                     if tab.picker._form.isRowVisible(row)}
            assert shown == expected, suffix
            assert tab._site_form.isRowVisible(tab.lat) == ("lat" in needed)
            assert tab._site_form.isRowVisible(tab.lon) == ("lon" in needed)
            assert tab._site_form.isRowVisible(tab.utc) == ("utc_offset" in needed)
            assert tab._site_box.isHidden() == (suffix in ("DT_OF", "DT_DV"))
            assert tab._opt_box.isHidden() == (method == "nighttime")

            args = _captured_run(tab)
            assert args[4] == {"method": method, "mode": mode, "suffix": suffix,
                               "operation": f"NEE partitioning ({suffix})"}
            payload = tab._compute_payload(*args)

            lib_inputs = {n: df[_PART_COLS[n]] for n in (*needed, *optional)
                          if n in _PART_COLS}
            lib_coords = {k: v for k, v in dict(lat=46.815, lon=9.855,
                                                utc_offset=1).items() if k in needed}
            expected_df = PartitioningNEE(df["NEE_CUT_REF_orig"], method=method,
                                          mode=mode, verbose=0, **lib_inputs,
                                          **lib_coords).run().results
            gpp, reco = f"GPP_{suffix}", f"RECO_{suffix}"
            assert gpp in payload and reco in payload
            assert payload[gpp].notna().sum() > 0
            pd.testing.assert_series_equal(payload[gpp], expected_df[gpp], check_exact=True)
            pd.testing.assert_frame_equal(payload, expected_df, check_exact=True)
            prov = payload.attrs[ATTRS_KEY][gpp]
            assert prov["parent"] == "NEE_CUT_REF_orig"
            assert prov["tags"] == ["partitioning", suffix.lower()]
            columns[suffix] = set(payload.columns)

            # Copy Python: method= and mode=, compiles, runs to the same result.
            code = tab._python_code()
            assert f"method={method!r}," in code and f"mode={mode!r}," in code
            assert "dv.flux.partition_nee(" in code
            ns = {"df": df}
            exec(compile(code, "<partitioning snippet>", "exec"), ns)
            pd.testing.assert_frame_equal(ns["results"], expected_df, check_exact=True)

            # The done handler reports this variant's columns.
            tab._on_done(payload)
            assert f"{suffix} columns" in tab.status.text()
            assert tab.add_btn.isEnabled()

        # Switching the mode switches the result columns.
        assert "GPP_NT_RP" not in columns["NT_OF"] and "GPP_NT_OF" not in columns["NT_RP"]
        assert "GPP_DT_RP" not in columns["DT_OF"] and "GPP_DT_OF" not in columns["DT_RP"]
        assert "GPP_DT_DV" in columns["DT_DV"] and "GPP_DT_OF" not in columns["DT_DV"]
        assert "GPP_NT_DV" in columns["NT_DV"] and "GPP_NT_OF" not in columns["NT_DV"]
    finally:
        site.manager.load_dict(snap)


def test_partitioning_tab_gapfilled_nee_is_optional_for_daytime_oneflux(app, partitioning_frames):
    # Daytime ONEFlux takes the gap-filled NEE only when given (L215): its
    # picker offers "(none)" and says optional, a "(none)" pick runs and copies
    # without nee_f, and the nighttime method needs the column again.
    from diive.gui.tabs.partitioning import PartitioningNEETab
    from diive.gui.widgets.column_picker import NONE_ITEM
    from diive.gui.widgets.partitioning_mode import set_combo_value

    df = partitioning_frames["daytime"]
    tab = _partitioning_tab("daytime", "oneflux", df)
    combo = tab.picker.combos()["nee_f"]
    label = tab.picker._form.labelForField(tab.picker._rows["nee_f"])
    assert combo.findText(NONE_ITEM) == 0
    assert "optional" in label.text()
    assert combo.currentText() == "NEE_CUT_REF_f"  # the pick stays

    combo.setCurrentText(NONE_ITEM)
    series_map = _captured_run(tab)[0]
    assert "nee_f" not in series_map and "nee" in series_map
    assert "nee_f=" not in tab._python_code()
    combo.setCurrentText("NEE_CUT_REF_f")
    assert _captured_run(tab)[0]["nee_f"].name == "NEE_CUT_REF_f"
    assert "nee_f=df['NEE_CUT_REF_f']," in tab._python_code()

    # Nighttime needs it: "(none)" goes away and the column a fresh nighttime
    # tab picks is picked again.
    fresh = PartitioningNEETab()
    fresh.widget()
    fresh.on_data_loaded(df)  # nighttime by default: no "(none)" entry
    fresh_pick = fresh.picker.combos()["nee_f"].currentText()
    assert fresh.picker.combos()["nee_f"].findText(NONE_ITEM) == -1
    assert fresh_pick in df.columns
    combo.setCurrentText(NONE_ITEM)
    set_combo_value(tab.method_combo, "nighttime")
    assert combo.findText(NONE_ITEM) == -1
    assert combo.currentText() == fresh_pick
    assert "optional" not in label.text()


def test_partitioning_tab_switch_keeps_picks_and_defaults_to_diive(app, partitioning_frames):
    # diive (ONEFlux with fixes) is the default mode, nighttime the default
    # method. A pick made for one variant survives a switch away and back, and
    # a result on screen keeps its own columns when the variant changes.
    from diive.gui.tabs.partitioning import PartitioningNEETab
    from diive.gui.widgets.partitioning_mode import set_combo_value

    df = partitioning_frames["daytime"]
    tab = PartitioningNEETab()
    tab.widget()
    tab.on_data_loaded(df)
    assert (tab.method, tab.mode) == ("nighttime", "diive")
    assert tab.mode_combo.currentText() == "diive (ONEFlux + fixes, default)"

    set_combo_value(tab.method_combo, "daytime")
    tab.picker.combos()["vpd"].setCurrentText("VPD_f")
    set_combo_value(tab.method_combo, "nighttime")
    assert not tab.picker._form.isRowVisible(tab.picker._rows["vpd"])
    set_combo_value(tab.method_combo, "daytime")
    assert tab.picker.picks()["vpd"] == "VPD_f"

    # Round trip: a saved state stores the values, not the labels.
    set_combo_value(tab.mode_combo, "reddyproc")
    state = tab.save_state()
    assert (state["method"], state["mode"]) == ("daytime", "reddyproc")
    tab2 = PartitioningNEETab()
    tab2.widget()
    tab2.on_data_loaded(df)
    tab2.restore_state(state)
    assert (tab2.method, tab2.mode) == ("daytime", "reddyproc")
    assert tab2.picker.picks()["vpd"] == "VPD_f"
    # A state saved before the diive mode existed has no mode: it keeps ONEFlux.
    tab3 = PartitioningNEETab()
    tab3.widget()
    tab3.on_data_loaded(df)
    tab3.restore_state({k: v for k, v in state.items() if k != "mode"})
    assert tab3.mode == "oneflux"


@pytest.mark.parametrize("old_label, method, mode, controls, expected_picks", [
    ("Nighttime partitioning (ONEFlux)", "nighttime", "oneflux",
     {"nee": "NEE_CUT_REF_orig", "ta": "Tair_orig", "sw_in": "Rg_orig",
      "nee_f": "NEE_CUT_REF_f", "ta_f": "Tair_f", "lat": 46.5},
     {"nee": "NEE_CUT_REF_orig", "nee_f": "NEE_CUT_REF_f", "ta_f": "Tair_f"}),
    ("Nighttime partitioning (REddyProc)", "nighttime", "reddyproc",
     {"nee": "NEE_CUT_REF_orig", "ta": "Tair_orig", "sw_in": "Rg_orig",
      "nee_f": "NEE_CUT_REF_f", "ta_f": "Tair_f", "lat": 46.5, "lon": 9.5},
     {"nee": "NEE_CUT_REF_orig", "nee_f": "NEE_CUT_REF_f"}),
    ("Daytime partitioning (ONEFlux)", "daytime", "oneflux",
     {"nee": "NEE_CUT_REF_orig", "ta": "Tair_orig", "sw_in": "Rg_orig",
      "ta_f": "Tair_f", "sw_in_f": "Rg_f", "vpd": "VPD_f", "vpd_kpa": False},
     # The old tab had no gap-filled NEE: it stays unset, not guessed (L325).
     {"nee": "NEE_CUT_REF_orig", "sw_in_f": "Rg_f", "vpd": "VPD_f",
      "nee_f": "(none)"}),
    # The old daytime REddyProc tab stored its gap-filled drivers as ta / sw_in.
    ("Daytime partitioning (REddyProc)", "daytime", "reddyproc",
     {"nee": "NEE_CUT_REF_orig", "ta": "Tair_f", "vpd": "VPD_f", "sw_in": "Rg_f",
      "nee_sd": "(none)", "lat": 46.5, "lon": 9.5, "vpd_kpa": False},
     {"nee": "NEE_CUT_REF_orig", "ta_f": "Tair_f", "sw_in_f": "Rg_f",
      "vpd": "VPD_f", "nee_sd": "(none)"}),
])
def test_project_restores_old_partitioning_tab_as_nee_partitioning(
        window, old_label, method, mode, controls, expected_picks):
    # Projects saved with one of the four old partitioning tabs reopen as the
    # one NEE partitioning tab, preset to the old variant, with its settings.
    from diive.gui import site
    snap = site.manager.as_dict()
    try:
        site.manager.configured = False   # lat/lon must come from the project
        window._close_all_menu_tabs()
        window._restore_tabs([{"label": old_label, "title": f"{old_label} 1",
                               "pinned": False, "state": {"controls": controls}}])
        assert [t._menu_label for t in window._menu_tab_list] == ["NEE partitioning"]
        tab = window._menu_tab_list[0]
        assert _tabs(window)[-1] == "NEE partitioning 1"
        assert (tab.method, tab.mode) == (method, mode)
        picks = tab.picker.picks()
        for key, col in expected_picks.items():
            assert picks[key] == col, key
        if "lat" in controls:
            assert tab.lat.value() == controls["lat"]
        if "lon" in controls:
            assert tab.lon.value() == controls["lon"]
        if "vpd_kpa" in controls:
            assert tab.vpd_kpa_cb.isChecked() is controls["vpd_kpa"]
        # No "saved selection no longer available" warning for hidden inputs.
        assert "no longer available" not in tab.status.text()
        if (method, mode) == ("daytime", "oneflux"):
            # Neither the run nor Copy Python passes a gap-filled NEE.
            code = tab._python_code()
            assert code is not None and "nee_f" not in code
            calls = []
            tab._runner.run = lambda fn, *args: calls.append(args)
            tab._run()
            assert len(calls) == 1
            series_map = calls[0][0]
            assert "nee_f" not in series_map
            assert series_map["nee"].name == "NEE_CUT_REF_orig"
            tab._set_running(False)
    finally:
        site.manager.load_dict(snap)


@pytest.mark.parametrize("nee_f", ["NEE_CUT_REF_f", "(none)"])
def test_project_keeps_saved_gapfilled_nee_of_nee_partitioning_tab(window, nee_f):
    # A tab saved by the NEE partitioning tab itself keeps its gap-filled NEE
    # pick (or its "(none)"): only old daytime ONEFlux tabs get "(none)".
    window._close_all_menu_tabs()
    window._restore_tabs([{
        "label": "NEE partitioning", "title": "NEE partitioning 1",
        "pinned": False,
        "state": {"method": "daytime", "mode": "oneflux",
                  "controls": {"nee": "NEE_CUT_REF_orig", "nee_f": nee_f,
                               "sw_in_f": "Rg_f", "vpd": "VPD_f"}}}])
    tab = window._menu_tab_list[0]
    assert (tab.method, tab.mode) == ("daytime", "oneflux")
    assert tab.picker.picks()["nee_f"] == nee_f
    code = tab._python_code()
    assert code is not None
    assert ("nee_f" in code) is (nee_f != "(none)")


def test_old_partitioning_menu_labels_are_gone(app):
    # The menu has one partitioning entry; the old labels only migrate projects.
    from diive.gui.app import _MERGED_MENU_TABS
    from diive.gui.registry import MENU_TAB_CLASSES, MENU_TABS
    assert "NEE partitioning" in MENU_TABS["Flux"]
    for old in _MERGED_MENU_TABS:
        assert old not in MENU_TAB_CLASSES
        assert _MERGED_MENU_TABS[old][0] == "NEE partitioning"


def test_partitioning_tabs_refuse_to_run_without_site_coords(app, example_year):
    # The lat/lon/UTC spin boxes default to 0/0/0 and _seed_site leaves them there
    # when the site is unset, so an unguarded run would partition at (0, 0) on UTC
    # and return plausible-looking GPP/RECO. Every coordinate-consuming variant
    # must refuse, the way the outlier and correction tabs already do.
    from diive.gui import site
    from diive.gui.tabs.partitioning import PartitioningNEETab
    from diive.gui.widgets.partitioning_mode import set_combo_value

    # Set the flag directly (as the meteo-screening test above does): load_dict({})
    # early-returns on an empty dict, so it would silently leave a site configured
    # by an earlier test in place.
    saved = site.manager.configured
    try:
        site.manager.configured = False
        assert not site.manager.configured

        tab = PartitioningNEETab()
        tab.widget()
        tab.on_data_loaded(example_year)
        for method, mode, suffix in _PART_VARIANTS:
            set_combo_value(tab.method_combo, method)
            set_combo_value(tab.mode_combo, mode)
            tab.status.setText("")
            if suffix in ("DT_OF", "DT_DV"):
                # Daytime ONEFlux (and diive) splits on measured Rg, not solar geometry: no
                # coords, no guard.
                assert not tab.needs_coords
                assert not tab._coords_missing()
                continue
            assert tab.needs_coords, f"{suffix} should declare a coordinate need"
            tab._run()
            QApplication.processEvents()
            assert not tab._runner.is_running, f"{suffix} started a run"
            assert "Project settings" in tab.status.text()
            # The snippet would otherwise carry lat=0.0, lon=0.0.
            assert tab._python_code() is None
    finally:
        site.manager.configured = saved


def test_partitioning_tab_uses_project_utc_offset(app):
    # The offset is read-only and comes from Project settings: the tab shows it
    # (or a warning when unset), runs and generates code with it, ignores an
    # offset saved by an older project, and blocks adding a result computed
    # before the settings changed.
    import numpy as np
    from diive.gui import site
    from diive.gui.tabs.partitioning import PartitioningNEETab
    from diive.gui.widgets.partitioning_mode import set_combo_value
    from diive.gui.widgets.project_offset import ProjectUtcOffset

    idx = pd.date_range("2024-06-01", periods=48 * 5, freq="30min",
                        name="TIMESTAMP_MIDDLE")
    cols = {"nee": "NEE_orig", "ta": "TA_orig", "sw_in": "SW_IN_orig",
            "nee_f": "NEE_f", "ta_f": "TA_f"}
    df = pd.DataFrame({c: np.arange(len(idx), dtype=float) for c in cols.values()},
                      index=idx)
    snap = site.manager.as_dict()
    try:
        site.manager.configured = False
        tab = PartitioningNEETab()
        tab.widget()
        set_combo_value(tab.mode_combo, "reddyproc")   # nighttime REddyProc
        assert isinstance(tab.utc, ProjectUtcOffset)
        assert tab.utc.text() == "not set" and not tab.utc.warning_mark.isHidden()

        site.manager.update(name="X", latitude=46.8, longitude=9.8, elevation=0.0,
                            utc_offset=2)
        assert tab.utc.text() == "UTC+02:00" and tab.utc.warning_mark.isHidden()
        tab.on_data_loaded(df)
        for key, col in cols.items():
            tab.picker.combos()[key].setCurrentText(col)
        args = _captured_run(tab)
        assert args[1]["utc_offset"] == 2                  # coords -> library class
        assert "utc_offset=2," in tab._python_code()

        state = tab.save_state()
        assert "utc" not in state["controls"]
        state["controls"]["utc"] = 5                      # an older project's offset
        tab.restore_state(state)
        assert tab.utc.value() == 2

        tab._results = pd.DataFrame({"RECO_NT_RP": [1.0]})
        tab.add_btn.setEnabled(True)
        site.manager.update(name="X", latitude=46.8, longitude=9.8, elevation=0.0,
                            utc_offset=1)
        assert not tab.add_btn.isEnabled()
        assert "Project settings changed" in tab.status.text()
    finally:
        site.manager.load_dict(snap)


def test_potrad_tab_uses_project_utc_offset(app):
    # SW_IN_POT uses the project offset; changing it stales the result.
    from diive.gui import site
    from diive.gui.tabs.derived_potrad import PotradTab

    idx = pd.date_range("2024-06-01", periods=48 * 3, freq="30min",
                        name="TIMESTAMP_MIDDLE")
    df = pd.DataFrame({"TA": 15.0}, index=idx)
    snap = site.manager.as_dict()
    try:
        site.manager.update(name="X", latitude=46.8, longitude=9.8559, elevation=0.0,
                            utc_offset=2)
        tab = PotradTab()
        tab.widget()
        tab.on_data_loaded(df)
        assert tab.utc.text() == "UTC+02:00"
        tab._calculate()
        expected = dv.variables.potrad(df.index, lat=46.8, lon=9.8559, utc_offset=2)
        pd.testing.assert_series_equal(tab._result, expected)
        assert "utc_offset=2" in tab._python_code()

        site.manager.update(name="X", latitude=46.8, longitude=9.8559, elevation=0.0,
                            utc_offset=1)
        assert tab._result is None and not tab.add_btn.isEnabled()
    finally:
        site.manager.load_dict(snap)


def test_flux_chain_tab_uses_project_settings(app):
    # The site coordinates and the UTC offset come from Project settings (L318):
    # init_flux_data and the generated script get the project's values, values
    # saved by an older project are ignored, a settings change after a run
    # blocks adding its results, and an unset site refuses to run or copy.
    from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
    from diive.gui import site
    from diive.gui.tabs.fluxchain import FluxChainTab

    df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07-01":"2024-07-03"]
    snap = site.manager.as_dict()
    try:
        site.manager.update(name="FI-Hyy", latitude=61.85, longitude=24.29,
                            elevation=181.0, utc_offset=2)
        tab = FluxChainTab()
        tab.widget()
        tab.on_data_loaded(df)
        # Read-only mirrors showing the project's site.
        assert tab.site_lat.value() == 61.85 and not tab.site_lat.isEnabled()
        assert tab.site_lon.value() == 24.29 and not tab.site_lon.isEnabled()
        assert tab.utc_offset.text() == "UTC+02:00"
        ik = tab._init_kwargs()
        assert (ik["site_lat"], ik["site_lon"], ik["utc_offset"]) == (61.85, 24.29, 2)
        code = tab._code()
        assert "site_lat=61.85," in code and "site_lon=24.29," in code
        assert "utc_offset=2," in code
        assert "47.42" not in code and "8.49" not in code

        # A project saved before the fix carries its own coordinates and offset:
        # it opens, and Project settings win.
        state = tab.save_state()
        assert not {"site_lat", "site_lon", "utc_offset"} & set(state["controls"])
        state["controls"].update(site_lat=47.42, site_lon=8.49, utc_offset=5)
        tab.restore_state(state)
        ik = tab._init_kwargs()
        assert (ik["site_lat"], ik["site_lon"], ik["utc_offset"]) == (61.85, 24.29, 2)
        assert tab.site_lat.value() == 61.85

        def run(idx):
            plan = tab._level_plan(idx)
            assert plan is not None
            tab._level_worker(plan, tab._data, tab._df)
            QApplication.processEvents()

        run(0)
        run(1)
        meta = tab._data.meta
        assert (meta.site_lat, meta.site_lon, meta.utc_offset) == (61.85, 24.29, 2)
        assert tab._level_add_btns[1].isEnabled()

        # Coordinates edited in Project settings: L2 was initialized with the old
        # ones, so it can no longer be added.
        site.manager.update(name="FI-Hyy", latitude=61.8475, longitude=24.29,
                            elevation=181.0, utc_offset=2)
        assert tab.site_lat.value() == 61.8475
        assert not tab._level_add_btns[1].isEnabled()
        assert "Project settings changed" in tab.summary.toPlainText()
        # Back to the values the chain ran with: adding is allowed again.
        site.manager.update(name="FI-Hyy", latitude=61.85, longitude=24.29,
                            elevation=181.0, utc_offset=2)
        assert tab._level_add_btns[1].isEnabled()
        # Only the offset changes: adding is blocked too.
        site.manager.update(name="FI-Hyy", latitude=61.85, longitude=24.29,
                            elevation=181.0, utc_offset=3)
        assert not tab._level_add_btns[1].isEnabled()
        assert "Project settings changed" in tab.summary.toPlainText()
        emitted = []
        tab.featuresCreated.connect(emitted.append)
        tab._add_level(1)
        assert emitted == []

        # No site configured: no initialization, no run-all, no script.
        site.manager.configured = False
        site.manager.changed.emit()
        assert "No site configured" in tab.site_note.text()
        started = []
        tab._level_worker = lambda plan, base, df: started.append(plan)  # no real run
        tab._worker = lambda *args: started.append(args)
        for attempt in (lambda: tab._run_level(0), tab._run, tab._code):
            tab.summary.clear()
            assert attempt() is None
            assert "no coordinates are configured" in tab.summary.toPlainText()
        assert started == [] and not tab._running
    finally:
        site.manager.load_dict(snap)


def test_combine_variables_tab_reports_records_lost_to_one_sided_gaps(app):
    # An arithmetic combination is defined only where BOTH variables were
    # measured, so records present in exactly one are lost. Only the result is
    # plotted, so the count has to be stated outright.
    import numpy as np
    import pandas as pd
    from diive.gui.tabs.combine_variables import CombineVariablesTab

    ix = pd.date_range("2023-01-01", periods=1000, freq="30min",
                       name="TIMESTAMP_MIDDLE")
    rng = np.random.RandomState(0)
    a = pd.Series(rng.randn(1000), index=ix, name="NEE"); a.iloc[:150] = np.nan
    b = pd.Series(rng.randn(1000), index=ix, name="RECO"); b.iloc[900:] = np.nan
    df = pd.DataFrame({"NEE": a, "RECO": b})

    tab = CombineVariablesTab()
    tab.widget()
    tab.on_data_loaded(df)
    # The identity-fill option is gone: a combination is always overlap-only.
    assert not hasattr(tab, "overlap_cb")

    tab._vars[1], tab._vars[2] = "NEE", "RECO"
    tab.method.setCurrentIndex(tab.method.findData("subtract"))
    tab._recombine()
    QApplication.processEvents()

    # 150 NEE-only gaps + 100 RECO-only gaps -> 750 of 1000 records survive.
    assert int(tab._combined.notna().sum()) == 750
    status = tab.status.text()
    assert "750 values" in status
    assert "250 record(s) dropped" in status
    assert "100 only NEE" in status and "150 only RECO" in status

    # Gap-filling spans the union, so it loses nothing and says so instead.
    tab.method.setCurrentIndex(tab.method.findData("fillgaps"))
    tab._recombine()
    QApplication.processEvents()
    assert int(tab._combined.notna().sum()) == 1000
    assert "nothing dropped" in tab.status.text()

    # The emitted snippet no longer carries the removed argument.
    assert "keep_overlap_only" not in (tab._python_code() or "")


def test_combine_variables_tab_marks_exact_zeros(app):
    # "Mark zeros" is offered only for the difference (where zero means the two
    # variables agree) and overlays a second heatmap image painting those cells. The
    # comparison is exact float equality, so the count is always stated — a
    # highlight that paints nothing must not read as "no cells matched".
    import numpy as np
    import pandas as pd
    from diive.gui.tabs.combine_variables import CombineVariablesTab

    ix = pd.date_range("2023-01-01", periods=480, freq="30min",
                       name="TIMESTAMP_MIDDLE")
    a = pd.Series(np.arange(480, dtype=float), index=ix, name="A")
    same = a.copy()          # A - SAME is exactly zero everywhere
    same.iloc[100:] += 0.5   # ... except for the first 100 records
    df = pd.DataFrame({"A": a, "SAME": same, "OFF": a + 0.5})

    tab = CombineVariablesTab()
    root = tab.widget()
    root.show()  # isVisible() is False for every widget of an unshown window
    tab.on_data_loaded(df)
    tab._assign(1, "A")
    tab._assign(2, "SAME")

    tab.method.setCurrentIndex(tab.method.findData("multiply"))
    QApplication.processEvents()
    assert not tab.zero_check.isVisible()
    tab.method.setCurrentIndex(tab.method.findData("subtract"))
    QApplication.processEvents()
    assert tab.zero_check.isVisible() and tab.zero_color_btn.isVisible()

    n_images = len(tab.slot3.canvas.fig.axes[0].get_images())
    tab.zero_check.setChecked(True)
    QApplication.processEvents()
    # The overlay is a second image in the picked colour, on top of the heatmap,
    # with a value exactly where the difference is zero and nothing elsewhere.
    images = tab.slot3.canvas.fig.axes[0].get_images()
    assert len(images) == n_images + 1
    overlay = images[-1]
    assert overlay.cmap(0.0)[:3] == (0.0, 0.0, 0.0)
    base = np.ma.asarray(images[0].get_array()).filled(np.nan)
    marked = ~np.ma.getmaskarray(np.ma.masked_invalid(overlay.get_array()))
    assert marked.sum() == 100
    assert np.array_equal(marked, base == 0)
    assert "100 record(s) exactly zero" in tab.status.text()

    # No exact zeros: no overlay, and the status says so rather than staying mute.
    tab._assign(2, "OFF")
    QApplication.processEvents()
    assert len(tab.slot3.canvas.fig.axes[0].get_images()) == n_images
    assert "No record is exactly zero" in tab.status.text()

    tab.zero_check.setChecked(False)
    QApplication.processEvents()
    assert "exactly zero" not in tab.status.text()


def test_preview_heatmaps_follow_the_app_wide_colormap(app):
    # Every heatmap the tabs render as a preview honours theme.manager.heatmap_cmap
    # (edited in Appearance), instead of each tab hardcoding the library default.
    import numpy as np
    import pandas as pd
    from diive.gui import theme
    from diive.gui.tabs.combine_variables import CombineVariablesTab
    from diive.gui.tabs.settings import SettingsTab

    saved = theme.manager.heatmap_cmap
    try:
        settings = SettingsTab()
        settings.widget()
        settings.cmap_combo.setCurrentText("cividis")
        assert theme.manager.heatmap_cmap == "cividis"
        assert theme.manager.as_dict()["heatmap_cmap"] == "cividis"

        ix = pd.date_range("2023-01-01", periods=480, freq="30min",
                           name="TIMESTAMP_MIDDLE")
        df = pd.DataFrame({"A": pd.Series(np.arange(480, dtype=float), index=ix)})
        tab = CombineVariablesTab()
        tab.widget()
        tab.on_data_loaded(df)
        tab._assign(1, "A")
        QApplication.processEvents()
        # The heatmap is drawn as an image (as_image), a mesh when the grid is
        # not even: check whichever artist holds the colours.
        def _grid(ax):
            return (ax.get_images() or ax.collections)[0]

        assert _grid(tab.slot1.canvas.fig.axes[0]).cmap.name == "cividis"

        # The per-tab dropdown overrides it for that tab only.
        tab.cmap_combo.setCurrentText("magma")
        QApplication.processEvents()
        assert _grid(tab.slot1.canvas.fig.axes[0]).cmap.name == "magma"
        assert theme.manager.heatmap_cmap == "cividis"
    finally:
        theme.manager.heatmap_cmap = saved


def _stub_pyvista_canvas(monkeypatch):
    """Replace the 3-D tabs' GL canvas with a recording stub.

    VTK cannot create an OpenGL window under the offscreen Qt platform, so the
    real `Pyvista3DCanvas` can't be built in tests. Mesh construction itself is
    pure CPU work, so a stub plotter lets the whole render pipeline run.
    """
    from PySide6.QtWidgets import QWidget

    import diive.gui.tabs.surface3d as surface3d

    class _StubPlotter:
        def __init__(self):
            self.meshes = []

        def clear(self):
            self.meshes.clear()

        def add_mesh(self, mesh, **_kw):
            self.meshes.append(mesh)

        def show_axes(self):
            pass

    class _StubCanvas(QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.plotter = _StubPlotter()

        def on_interaction_start(self, _cb):
            pass

        def on_first_show(self, _cb):
            pass

        def clear(self):
            self.plotter.clear()

        def render(self):
            pass

        def set_view(self, *_a, **_kw):
            pass

        def apply_shadows(self, *_a, **_kw):
            pass

    monkeypatch.setattr(surface3d, "Pyvista3DCanvas", _StubCanvas)


def test_surface3d_export_texture_rows_not_mirrored(app):
    # The VR / PowerPoint export bakes the colormap into an image texture, one
    # texel per grid cell with image row i = grid row i. glTF (and trimesh) put
    # the texture origin at the LOWER left -- image row = (1 - v) * (rows - 1) --
    # so a top-left v mapping samples row d-1-i and mirrors the colours along the
    # date axis (an annual surface paints the winter ridge in summer colours).
    # Both export paths (smooth sheet, extruded bars) must map row i to texel i.
    pytest.importorskip("trimesh")
    import numpy as np
    from PIL import Image
    from trimesh.visual import uv_to_color

    from diive.gui.tabs.surface3d import Surface3DTab

    d, t = 4, 2
    # Monotone along the date (row) axis: each row a distinct grey, so a flipped
    # row mapping is unmistakable.
    z = np.tile(np.arange(d, dtype=float)[:, None], (1, t))
    height = z / z.max()
    xn = np.arange(t, dtype=float)
    yn = np.arange(d, dtype=float)
    grey = (z / z.max() * 255).astype(np.uint8)
    image = Image.fromarray(np.repeat(grey[:, :, None], 3, axis=2))

    tab = Surface3DTab()  # arrays only; no widgets needed
    # Vertex -> grid row: the smooth sheet is one vertex per cell in row-major
    # order, the extruded style 8 box corners per (row-major) measured cell.
    cases = {
        "smooth": (tab._smooth_export_arrays(xn, yn, height, np.isfinite(z), d, t),
                   np.repeat(np.arange(d), t)),
        "extruded": (tab._extruded_export_arrays(xn, yn, height, z, d, t),
                     np.repeat(np.arange(d), t * 8)),
    }
    for style, ((_verts, faces, uv), rows) in cases.items():
        assert faces is not None and len(uv) == len(rows), style
        sampled = uv_to_color(uv, image)[:, 0]
        np.testing.assert_array_equal(sampled, grey[rows, 0], err_msg=style)
        # Guard the specific failure mode: the reversed mapping must be wrong.
        assert not np.array_equal(sampled, grey[rows[::-1], 0]), style


def test_surface3d_export_state_cleared_when_render_shows_nothing(app, monkeypatch):
    # The export buttons gate on the stashed relief (`_grid_height`), so a render
    # that produced nothing must clear it -- otherwise "VR (.glb)" / "3-D print
    # (.stl)" write the PREVIOUS variable's surface under the current target's
    # filename. Two paths reach that state: an all-NaN grid (Surface3DTab) and
    # `_grid_data()` returning None (the X/Y/Z subclass, e.g. an unset role).
    pytest.importorskip("pyvista")
    import numpy as np

    _stub_pyvista_canvas(monkeypatch)
    from diive.gui.tabs.surface3d import Surface3DTab
    from diive.gui.tabs.surfacexyz import SurfaceXYZTab

    idx = pd.date_range("2024-06-01", periods=48 * 20, freq="30min",
                        name="TIMESTAMP_MIDDLE")
    df = pd.DataFrame({"A": np.sin(np.arange(len(idx)) / 10.0),
                       "ALL_NAN": np.nan}, index=idx)

    tab = Surface3DTab()
    tab.widget()
    tab.on_data_loaded(df)
    QApplication.processEvents()
    assert tab._target == "A" and tab._grid_height is not None

    tab._on_select("ALL_NAN")            # canvas clears; nothing to export
    QApplication.processEvents()
    assert tab._target == "ALL_NAN"
    assert tab._grid_height is None and tab._grid_z is None
    assert tab._grid_xn is None and tab._grid_yn is None
    assert tab._grid_style is None

    # X/Y/Z subclass: the same guard has to hold when the gridding is skipped.
    rng = np.random.RandomState(0)
    n = 500
    xyz = pd.DataFrame(
        {"X": rng.rand(n) * 10, "Y": rng.rand(n) * 10, "Z": rng.randn(n)},
        index=pd.date_range("2024-01-01", periods=n, freq="30min",
                            name="TIMESTAMP_MIDDLE"))
    xyz_tab = SurfaceXYZTab()
    xyz_tab.widget()
    xyz_tab.on_data_loaded(xyz)
    QApplication.processEvents()
    assert xyz_tab._grid_height is not None

    # A Z role that isn't a real column (e.g. a stale restored pick) skips the
    # gridding entirely.
    combo = xyz_tab.picker.combos()["z"]
    combo.addItem("NOT_A_COLUMN")
    combo.setCurrentText("NOT_A_COLUMN")
    QApplication.processEvents()
    assert xyz_tab._grid_data() is None
    assert xyz_tab._grid_height is None and xyz_tab._grid_style is None


def test_surfacexyz_lost_role_does_not_repeat_a_kept_role(app, monkeypatch):
    # A data push keeps each role whose column is still there (L338). A role that lost
    # its column is seeded again, but never to a column a kept role holds (L426): by
    # position it took 'b', which X already shows.
    pytest.importorskip("pyvista")
    import numpy as np

    _stub_pyvista_canvas(monkeypatch)
    from diive.gui.tabs.surfacexyz import SurfaceXYZTab

    rng = np.random.RandomState(0)
    idx = pd.date_range("2024-01-01", periods=300, freq="30min", name="TIMESTAMP_MIDDLE")
    df = pd.DataFrame(rng.rand(len(idx), 4), columns=list("abcd"), index=idx)
    tab = SurfaceXYZTab()
    tab.widget()
    tab.on_data_loaded(df)
    QApplication.processEvents()
    combos = tab.picker.combos()
    for key, col in (("x", "b"), ("y", "c"), ("z", "d")):
        combos[key].setCurrentText(col)
    QApplication.processEvents()
    assert tab.picker.picks() == {"x": "b", "y": "c", "z": "d"}

    tab.on_data_loaded(df.drop(columns="c").assign(e=rng.rand(len(idx))))
    QApplication.processEvents()
    assert tab.picker.picks() == {"x": "b", "y": "a", "z": "d"}


def test_surface3d_rolling_window_is_n_rows_wide():
    # "Y cell (days)" is documented (docstring + tooltip) as the *window width*,
    # so a rolling window of n must span exactly n rows. `i-half : i+half+1` with
    # half = n//2 spanned n+1 rows for every even n, smoothing one day too wide.
    pytest.importorskip("pyvista")
    import numpy as np

    from diive.gui.tabs.surface3d import _roll_rows

    z = np.arange(10, dtype=float).reshape(10, 1)  # one column, row value = row
    # Even n: no exact centre, so half the rows before and the rest after.
    assert _roll_rows(z, 4, np.nanmean)[5, 0] == np.mean([3, 4, 5, 6])
    assert _roll_rows(z, 2, np.nanmean)[5, 0] == np.mean([4, 5])
    # Odd n: symmetric around the row (unchanged).
    assert _roll_rows(z, 5, np.nanmean)[5, 0] == np.mean([3, 4, 5, 6, 7])
    assert _roll_rows(z, 1, np.nanmean)[5, 0] == 5.0
    # A window's own width, counted: the count reducer must return exactly n away
    # from the edges, for every n.
    count = lambda a, axis=0: np.sum(np.isfinite(a), axis=axis)
    for n in range(1, 7):
        assert _roll_rows(z, n, count)[5, 0] == n, n
    # Gap cells stay gaps regardless of the width.
    gappy = z.copy()
    gappy[5, 0] = np.nan
    assert np.isnan(_roll_rows(gappy, 4, np.nanmean)[5, 0])



def _menu_tab_actions(window):
    """Every menu QAction that opens a tab, keyed by its label."""
    from PySide6.QtGui import QAction
    from diive.gui.registry import MENU_TAB_CLASSES
    acts = {}
    for act in window.findChildren(QAction):
        label = act.data()
        if isinstance(label, str) and label in MENU_TAB_CLASSES:
            acts[label] = act
    return acts


def test_menu_actions_carry_their_label(window, monkeypatch):
    """Every menu-tab entry is wired, with the right label, and '&' escaped.

    The actions route through `data()` + a bound method (never a `self`-capturing
    lambda, which Qt holds C++-side and which pinned every MainWindow in memory),
    so the label an action carries is the whole wiring -- if it is wrong the menu
    opens the wrong tab.
    """
    from diive.gui.registry import MENU_TABS
    acts = _menu_tab_actions(window)
    expected = {label for group in MENU_TABS.values() for label in group}
    assert expected <= set(acts)
    for label, act in acts.items():
        # '&' is escaped so Qt doesn't read it as a mnemonic ("Gaps & coverage").
        assert act.text() == label.replace("&", "&&")

    # Triggering routes each action to _open_menu_tab with its own label.
    opened = []
    monkeypatch.setattr(window, "_open_menu_tab", opened.append)
    for act in acts.values():
        act.trigger()
    assert opened == list(acts)


def test_menu_action_opens_its_tab(window):
    """End-to-end: triggering the action really opens that tab (not just a call)."""
    acts = _menu_tab_actions(window)
    for label in ("Time series", "Histogram", "Metadata explorer"):
        acts[label].trigger()
        tab = window._menu_tab_list[-1]
        assert tab._menu_label == label
        assert window._tabwidget.currentWidget() is tab.widget()


def test_tab_context_menu_pins_tab(window, monkeypatch):
    """The tab right-click menu still pins/unpins the tab it was opened on."""
    from diive.gui.widgets.menu import studio_menu
    # `_tab_context_menu` blocks in `menu.exec`; fire the entry instead of showing it.
    monkeypatch.setattr(type(studio_menu()), "exec",
                        lambda self, *args: self.actions()[0].trigger())
    window._open_menu_tab("Time series")
    tab = window._menu_tab_list[-1]
    bar = window._tabwidget.tabBar()
    pos = bar.tabRect(window._tabwidget.indexOf(tab.widget())).center()
    window._tab_context_menu(pos)
    assert tab in window._pinned
    window._tab_context_menu(pos)  # menu now offers "Unpin"
    assert tab not in window._pinned


def test_mainwindow_is_garbage_collectable(app):
    """A dropped MainWindow must actually be freed.

    Menu actions used to be wired with a lambda that captured `self`. The QAction
    is parented to the window and Qt holds the lambda inside the connection on
    the C++ side, so the loop window -> QAction -> connection -> lambda -> window
    had no link Python could see and `gc` could never break it: measured 4
    windows built, dropped, `gc.collect()` -> 4 still live (stubbing out
    `_build_menus` freed all 4, which is how it was isolated). Every window
    subscribes to the app-wide singletons (theme, metadata, site, events, db), so
    a leaked one keeps re-rendering on every edit for the rest of the session.
    Bound methods, whose receiver PySide6 holds only weakly, are the fix -- see
    `MainWindow._menu_tab_action`.
    """
    import weakref
    from diive.gui.app import MainWindow

    refs = []
    for _ in range(3):
        win = MainWindow(config={}, autoload=False)
        refs.append(weakref.ref(win))
        del win
    gc.collect()
    QApplication.processEvents()
    gc.collect()
    assert [r() for r in refs] == [None, None, None]


# --- gui/icons.py ----------------------------------------------------------


def _icon_image(icon, size=16, dpr=1.0):
    """The pixels a `QIcon` actually hands the widget at `size` and `dpr`."""
    from PySide6.QtCore import QSize
    return icon.pixmap(QSize(size, size), dpr).toImage()


def _opaque_ink(img):
    """(ink pixels, fully opaque ink pixels) -- a blur measure for thin lines."""
    ink = opaque = 0
    for y in range(img.height()):
        for x in range(img.width()):
            alpha = (img.pixel(x, y) >> 24) & 0xFF
            if alpha:
                ink += 1
                opaque += alpha > 250
    return ink, opaque


def _glyph_functions():
    from diive.gui import icons
    return [(n, f) for n, f in vars(icons).items()
            if n.startswith("_ln_") and callable(f)]


def test_menu_icon_for_derived_variable_calculators(app):
    """The Variables > Calculate entries get the gear, not the generic glyph.

    The rule keyed on "calculate", which is only ever an `addSection` header
    (`app.py`) -- Qt renders those without an icon and never passes them to
    `menu_icon` -- so the rule could not fire and both calculators fell back to
    the generic chart glyph.
    """
    from diive.gui import icons
    gear = _icon_image(icons._ln_gear())
    assert gear != _icon_image(icons._ln_generic())   # the two are distinguishable
    for label in ("VPD (TA + RH)", "Potential radiation"):
        assert _icon_image(icons.menu_icon(label)) == gear, label


def test_menu_icon_none_falls_back_to_generic(app):
    """`menu_icon(None)` must fall back, as its docstring promises, not raise."""
    from diive.gui import icons
    generic = _icon_image(icons._ln_generic())
    assert _icon_image(icons.menu_icon(None)) == generic
    assert _icon_image(icons.menu_icon("")) == generic


def test_menu_icon_label_routing_is_stable(app):
    """The load-bearing `_LINE_RULES` order still sends these labels home.

    Each of these only lands on the right glyph because a specific rule precedes
    a more general one that also matches ("gap-filling" before "gap", "reset"
    before "set to", "screening" before "database", ...).
    """
    from diive.gui import icons
    expected = {
        "MDS gap-filling": "_ln_gapfill",          # before "gap"
        "Gaps & coverage": "_ln_grid",
        "Reset to &full range": "_ln_reset",       # before "set to"
        "Set to value": "_ln_correction",
        "Meteo screening (database)": "_ln_steps",  # before "database"
        "Database explorer": "_ln_database",
        "Manual removal": "_ln_outlier",
        "Remove nighttime zero offset": "_ln_correction",   # before "time"
        "Time lag analysis": "_ln_lag",                     # before "time"
        "Time series": "_ln_chart",
        "Open &project...": "_ln_project",         # before "open"
        "&Open data file...": "_ln_folder",
    }
    for label, glyph in expected.items():
        assert _icon_image(icons.menu_icon(label)) ==                _icon_image(getattr(icons, glyph)()), label


def test_glyphs_never_use_the_truncating_drawline_overload(app):
    """No glyph may call `drawLine(x1, y1, x2, y2)`.

    That signature binds PySide6's `drawLine(int, int, int, int)` overload and
    truncates every fraction (4.2 -> 4), while the `QRectF` / `QPointF` / `_poly`
    calls beside it keep sub-pixel placement -- so a single glyph ends up mixing
    snapped and unsnapped geometry. `_line()` routes through `QPointF`.
    """
    from PySide6.QtGui import QPainter
    scalar_calls = []
    original = QPainter.drawLine
    current = {"glyph": None}

    def _spy(self, *args):
        if len(args) == 4:
            scalar_calls.append((current["glyph"], args))
        return original(self, *args)

    QPainter.drawLine = _spy
    try:
        for name, fn in _glyph_functions():
            current["glyph"] = name
            fn()
    finally:
        QPainter.drawLine = original
    assert scalar_calls == []


def test_line_helper_keeps_subpixel_coordinates(app):
    """`_line` must render the exact coordinates, not their truncation."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainter, QPixmap
    from diive.gui import icons

    def _render(draw):
        pm = QPixmap(16, 16)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(icons._line_pen(0.9))
        draw(p)
        p.end()
        return pm.toImage()

    exact = _render(lambda p: p.drawLine(QPointF(4.2, 9), QPointF(5.6, 9)))
    truncated = _render(lambda p: p.drawLine(4, 9, 5, 9))
    assert exact != truncated          # the fraction is visible at this size
    assert _render(lambda p: icons._line(p, 4.2, 9, 5.6, 9)) == exact


def test_menu_icons_are_painted_at_device_resolution(app, monkeypatch):
    """Icons are baked for the sharpest screen, not always at 16 physical px.

    A 16x16 bitmap tagged `devicePixelRatio` 1 is what Qt has to *upscale* at
    Windows 150%/200% display scaling, which smears every thin line. Painting
    the canvas at `16 * dpr` with the ratio set (and the painter scaled, so the
    glyph code keeps its 16x16 logical units) hands Qt a bitmap it can use
    as-is.
    """
    from PySide6.QtCore import QSize, Qt
    from diive.gui import icons

    monkeypatch.setattr(icons, "_device_pixel_ratio", lambda: 2.0)
    icon = icons.menu_icon("Heatmap date/time")
    pixmap = icon.pixmap(QSize(16, 16), 2.0)
    assert (pixmap.width(), pixmap.height()) == (32, 32)
    assert pixmap.devicePixelRatio() == 2.0
    assert pixmap.deviceIndependentSize().toSize() == QSize(16, 16)
    assert icon.availableSizes() == [QSize(32, 32)]   # nothing left to upscale

    # And it is sharp: the natively painted 32px glyph keeps solid ink, while
    # the upscaled 16px one is partial alpha everywhere.
    native = pixmap.toImage()
    monkeypatch.setattr(icons, "_device_pixel_ratio", lambda: 1.0)
    upscaled = _icon_image(icons.menu_icon("Heatmap date/time")).scaled(
        32, 32, Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation)
    assert _opaque_ink(native)[1] > 0.5 * _opaque_ink(native)[0]
    assert _opaque_ink(upscaled)[1] == 0


def test_glyphs_unchanged_at_device_pixel_ratio_one(app, monkeypatch):
    """On a ratio-1 screen the icons must still be painted one to one.

    Guards the `_canvas` rewrite from the other side: with the ratio at 1 the
    bitmap has to stay 16 physical pixels and `scale(1, 1)` a no-op, so the
    glyphs come out exactly as they did before -- no supersample-and-downscale,
    which would soften them on the machines that were fine.

    Asserting only the *delivered* 16x16 image would be vacuous: Qt downscales a
    32px bitmap on request, so `pixmap(16, 16)` is 16x16 either way. The painted
    size is what `availableSizes()` reports.
    """
    from PySide6.QtCore import QSize
    from diive.gui import icons
    monkeypatch.setattr(icons, "_device_pixel_ratio", lambda: 1.0)
    for name, fn in _glyph_functions():
        icon = fn()
        assert icon.availableSizes() == [QSize(16, 16)], name
        assert _opaque_ink(_icon_image(icon))[0] > 0, name   # it really drew ink


# --- unsaved changes (L324) and rename after delete (L337) -------------------

def _answer_save_prompt(monkeypatch, answer):
    """Answer the "Save changes?" question with `answer`; returns the list of
    questions asked."""
    from diive.gui import app as appmod
    asked = []

    def _ask(parent, question):
        asked.append(question)
        return answer

    monkeypatch.setattr(appmod, "ask_save_changes", _ask)
    return asked


def _make_change(window):
    """A change a project save keeps: a user tag on the first variable."""
    from diive.gui import metadata_store
    metadata_store.manager.add_user_tag(str(window._data.columns[0]), "keep")


def test_no_save_question_when_nothing_changed(window, monkeypatch):
    asked = _answer_save_prompt(monkeypatch, "cancel")
    QApplication.processEvents()  # deferred first renders must not count
    assert not window._has_unsaved_changes()
    assert not window.windowTitle().startswith("*")
    window._load_example()
    assert window.close()
    assert asked == []


def test_change_marks_title_and_save_clears_it(window, tmp_path):
    _make_change(window)
    assert window._has_unsaved_changes()
    assert window.windowTitle().startswith("*")
    assert window._write_project(tmp_path / "P.diive", "P")
    assert not window._has_unsaved_changes()
    assert not window.windowTitle().startswith("*")


def test_saved_note_counts_as_a_change(window):
    """The explorer saves a note without a signal: still an unsaved change."""
    from diive.gui import metadata_store
    metadata_store.manager.store.set_description(str(window._data.columns[0]), "n")
    assert window._has_unsaved_changes()


def test_close_with_unsaved_changes_cancel_keeps_window_open(window, monkeypatch):
    from diive.gui import app as appmod
    _make_change(window)
    asked = _answer_save_prompt(monkeypatch, "cancel")
    assert not window.close()
    assert window.isVisible()
    assert len(asked) == 1 and "closing" in asked[0]
    # The window still reacts to edits: its subscriptions were kept.
    window._modified = False
    _make_change(window)
    assert window._modified
    monkeypatch.setattr(appmod, "ask_save_changes", lambda *a: "discard")


def test_close_with_unsaved_changes_dont_save_closes(window, tmp_path, monkeypatch):
    from diive.core.io import project as projmod
    folder = tmp_path / "P.diive"
    window._project_dir, window._project_name = folder, "P"
    _make_change(window)
    asked = _answer_save_prompt(monkeypatch, "discard")
    assert window.close()
    assert len(asked) == 1
    assert not projmod.is_project(folder)  # nothing written


def test_close_with_save_writes_the_project_then_closes(window, tmp_path, monkeypatch):
    from diive.core.io import project as projmod
    from diive.core.io.project import load_project
    folder = tmp_path / "P.diive"
    window._project_dir, window._project_name = folder, "P"
    _make_change(window)
    var = str(window._data.columns[0])
    _answer_save_prompt(monkeypatch, "save")
    assert window.close()
    assert projmod.is_project(folder)
    assert "keep" in load_project(folder).metadata.get(var).tags
    assert not window._has_unsaved_changes()


def test_close_with_save_aborts_when_save_as_is_cancelled(window, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from diive.gui import app as appmod
    from diive.gui.widgets import save_project_dialog

    class _Dialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(save_project_dialog, "SaveProjectDialog", _Dialog)
    assert window._project_dir is None  # the example data: Save goes to Save as
    _make_change(window)
    _answer_save_prompt(monkeypatch, "save")
    assert not window.close()
    assert window.isVisible()
    monkeypatch.setattr(appmod, "ask_save_changes", lambda *a: "discard")


def test_close_with_save_aborts_when_the_save_fails(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from diive.core.io import project as projmod
    from diive.gui import app as appmod

    def _fail(folder, project):
        raise OSError("disk full")

    errors = []
    monkeypatch.setattr(projmod, "save_project", _fail)
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: errors.append(a[1])))
    window._project_dir, window._project_name = tmp_path / "P.diive", "P"
    _make_change(window)
    _answer_save_prompt(monkeypatch, "save")
    assert not window.close()
    assert errors == ["Save failed"]
    assert window._has_unsaved_changes()
    monkeypatch.setattr(appmod, "ask_save_changes", lambda *a: "discard")


def test_edit_during_a_save_keeps_the_window_modified(window, tmp_path, monkeypatch):
    from diive.core.io import project as projmod
    gate = threading.Event()
    real_save = projmod.save_project

    def gated_save(folder, project):
        gate.wait(10)
        return real_save(folder, project)

    monkeypatch.setattr(projmod, "save_project", gated_save)
    window._project_dir, window._project_name = tmp_path / "P.diive", "P"
    window._save_project()
    try:
        _make_change(window)  # after the snapshot, before the write is done
    finally:
        gate.set()
    window._wait_for_io()
    assert window._has_unsaved_changes()


def test_load_example_asks_before_discarding_changes(window, monkeypatch):
    before = window._full_data
    _make_change(window)
    asked = _answer_save_prompt(monkeypatch, "cancel")
    window._load_example()
    assert window._full_data is before
    assert len(asked) == 1 and "example" in asked[0]
    _answer_save_prompt(monkeypatch, "discard")
    window._load_example()
    assert window._full_data is not before
    assert not window._has_unsaved_changes()


def test_open_project_asks_before_discarding_changes(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    folder = tmp_path / "Other.diive"
    assert window._write_project(folder, "Other")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(folder)))
    before = window._full_data
    _make_change(window)

    asked = _answer_save_prompt(monkeypatch, "cancel")
    window._open_project()
    assert not window._io.is_running  # nothing started
    assert window._full_data is before and window._project_dir is None
    assert len(asked) == 1 and "project" in asked[0]

    _answer_save_prompt(monkeypatch, "discard")
    window._open_project()
    window._wait_for_io()
    QApplication.processEvents()
    assert window._project_dir == folder
    assert not window._has_unsaved_changes()
    assert not window.windowTitle().startswith("*")


def test_open_data_file_asks_only_when_replacing(window, monkeypatch, example_year):
    from PySide6.QtWidgets import QDialog
    from diive.gui import app as appmod

    class _Dialog:
        load_mode = "replace"

        def __init__(self, *args, **kwargs):
            self.dataframe = example_year.copy()
            self.source_name = "other.parquet"
            self.load_mode = _Dialog.load_mode

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(appmod, "OpenDataDialog", _Dialog)
    before = window._full_data
    _make_change(window)
    asked = _answer_save_prompt(monkeypatch, "cancel")
    window._open_file()
    assert window._full_data is before and len(asked) == 1

    _Dialog.load_mode = "add"  # merging keeps the current work: no question
    window._open_file()
    assert len(asked) == 1

    _Dialog.load_mode = "replace"
    _answer_save_prompt(monkeypatch, "discard")
    window._open_file()
    assert window._source == "other.parquet"
    assert not window._has_unsaved_changes()


def test_rename_to_the_name_of_a_deleted_variable(window, monkeypatch):
    """L337: the Metadata explorer must not bring a deleted variable's record
    back, and a rename onto that name must reach the data and every tab."""
    from PySide6.QtWidgets import QInputDialog, QMessageBox
    from diive.gui import metadata_store
    store = metadata_store.manager.store

    x, y = str(window._data.columns[0]), str(window._data.columns[1])
    window._open_menu_tab("Heatmap date/time")
    window._open_menu_tab("Metadata explorer")
    explorer = window._menu_tab_list[-1]
    explorer.select_variable(x)
    explorer._desc_edit.setPlainText("a note on x")  # typed, as the user would
    explorer._save_description()
    assert store.peek(x).description == "a note on x"

    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    window._delete_variable(x)
    QApplication.processEvents()
    assert x not in window._full_data.columns
    assert store.peek(x) is None  # the explorer rebuild did not re-create it

    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *a, **k: (x, True)))
    window._rename_one_variable(y)
    QApplication.processEvents()
    assert x in window._full_data.columns and y not in window._full_data.columns
    assert store.peek(x) is not None and store.peek(y) is None
    assert store.peek(x).description == ""  # not the deleted variable's note
    for tab in window._tabs:
        if not hasattr(tab, "varpanel"):
            continue
        window._tabwidget.setCurrentWidget(tab.widget())  # catch up if stale
        QApplication.processEvents()
        names = tab.varpanel.names()
        assert x in names and y not in names, tab.title


def test_rename_refused_by_the_store_leaves_the_data_unchanged(window, monkeypatch):
    """If the metadata store refuses a rename, the data keep their names too,
    and the user is told."""
    from PySide6.QtWidgets import QMessageBox
    from diive.gui import metadata_store
    x = str(window._data.columns[0])

    def _refuse(mapping):
        raise ValueError("refused")

    warnings = []
    monkeypatch.setattr(metadata_store.manager.store, "rename", _refuse)
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(a[2])))
    before = window._full_data
    window._rename_variables({x: "NEW_NAME"})
    assert window._full_data is before
    assert len(warnings) == 1 and "refused" in warnings[0]


# --- Run viewer (diive fluxchain view) --------------------------------------------------

_RUN_SITE = """
[site]
id = "CH-AWS"
lat = 46.583056
lon = 9.790639
utc_offset = 1

[input]
files = ["{pattern}"]
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"

[init]
nighttime_threshold = 20

[flux.FC]
ustar_thresholds = [0.1]
ustar_labels = ["CUT_50"]
"""


@pytest.fixture(scope="module")
def run_result(tmp_path_factory):
    """Result folder of diive fluxchain run, CH-AWS example data, up to L3.3."""
    from pathlib import Path
    from diive.configs.exampledata import DIR_PATH
    from diive.flux.postprocessingchain.site import run_site
    tmp = tmp_path_factory.mktemp("runviewer")
    files = Path(DIR_PATH) / "exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv"
    site = tmp / "CH-AWS.toml"
    site.write_text(_RUN_SITE.format(pattern=files.as_posix()), encoding="utf-8")
    return run_site(site, outdir=tmp / "run.diive", until="L3.3", figures=False)


def test_run_viewer_shows_levels(app, run_result):
    from diive.gui.runviewer import RunViewer
    viewer = RunViewer(run_result)
    _wait_for_worker(viewer)
    assert viewer.flux_combo.currentText() == "FC"
    assert viewer._data["FC"].level_ids == ["L2", "L3.1", "L3.2", "L3.3"]
    assert viewer.rail.card(3)._pill.text() == "saved"
    assert viewer.rail.card(4)._pill.text() == "not saved"
    # L2 is shown first: one view, the removed records counted
    assert [v.title for v in viewer.views] == ["Flux after the Level 2 quality flags"]
    assert "removed by this level" in viewer.status.text()
    assert len(viewer.canvas.fig.axes) >= 2  # time series + heatmap (+ colorbar)
    assert viewer.settings.rowCount() > 0
    assert viewer.summary.text() == viewer._result.fluxes["FC"].summary["L2"]

    viewer.select_level("L3.3")
    assert [v.title for v in viewer.views] == ["Flux after the u* filter, CUT_50"]
    title = viewer.canvas.fig.axes[0].get_title(loc="left")
    assert title == "Flux after the u* filter, CUT_50"

    viewer.select_level("L4.1")  # not saved
    assert viewer.views == []
    assert viewer.canvas.fig.axes == []
    assert "not saved" in viewer.summary.text()
    viewer.close()


def test_run_viewer_outlier_decision(app, run_result):
    import numpy as np
    from matplotlib.collections import PathCollection
    from diive.gui.runviewer import RunViewer

    def rejected_markers(ax):
        # Rejected records are drawn with a red edge, filled or hollow.
        return sum(len(c.get_offsets()) for c in ax.collections
                   if isinstance(c, PathCollection) and len(c.get_edgecolor())
                   and np.allclose(c.get_edgecolor()[0][:3], (0.898, 0.224, 0.208), atol=0.01))

    viewer = RunViewer(run_result)
    _wait_for_worker(viewer)
    viewer.select_level("L3.2")
    assert viewer.views[0].title == "How the outlier test decided (Hampel)"
    assert not viewer.range_combo.isHidden()
    dec = viewer.views[0].decision
    assert dec.agrees_with_saved
    flags = viewer._data["FC"].levels.level32.flags
    n_flag = int((flags.filter(like="OUTLIER_HAMPEL") == 2).sum().sum())
    assert n_flag > 0
    assert int(dec.records["rejected"].sum()) == n_flag
    # Series panel, day and night panels, settings card and two histograms
    axes = viewer.canvas.fig.axes
    assert len(axes) == 6
    assert rejected_markers(axes[0]) == n_flag
    assert rejected_markers(axes[1]) + rejected_markers(axes[2]) == n_flag
    assert f"{n_flag:,} of" in viewer.status.text()
    # Settings not set in the site file: the cell stays empty and holds the default
    row = viewer._rows.index("outlier_sigma_daytime")
    cell = viewer.settings.item(row, 1)
    assert cell.text() == ""
    assert cell.data(Qt.ItemDataRole.UserRole) == "5.5"
    assert "the default, 5.5" in cell.toolTip()
    # The first month of the data: its rejected records only
    viewer.range_combo.setCurrentIndex(1)
    month = dec.records.index[0].to_period("M")
    in_month = dec.records[dec.records.index.to_period("M") == month]
    assert rejected_markers(viewer.canvas.fig.axes[0]) == int(in_month["rejected"].sum())
    # The flux view of the level has no period selection
    viewer.view_combo.setCurrentIndex(1)
    assert viewer.views[1].title == "Flux after the outlier tests"
    assert viewer.range_combo.isHidden()
    assert viewer.canvas.auto_layout
    viewer.close()


def test_run_viewer_run_finished_failed(app, run_result):
    # A run that fails: runFinished(False), the folder is not read again.
    import sys
    from PySide6.QtCore import QProcess
    from diive.gui.runviewer import RunViewer
    viewer = RunViewer(run_result)
    _wait_for_worker(viewer)
    finished = []
    viewer.runFinished.connect(finished.append)
    process = QProcess(viewer)
    process.finished.connect(viewer._on_process_finished)
    viewer._process = process
    process.start(sys.executable, ["-c", "import sys; sys.exit(3)"])
    _wait_for_rerun(viewer, timeout=60)
    assert finished == [False]
    assert "exit code 3" in viewer.log_label.text()
    viewer.close()


def test_run_viewer_rejects_other_folder(app, tmp_path, monkeypatch):
    from diive.gui import runviewer
    shown = []
    monkeypatch.setattr(runviewer.QMessageBox, "warning",
                        lambda *args, **kwargs: shown.append(args[2]))
    viewer = runviewer.RunViewer()
    assert viewer.open_folder(tmp_path) is False
    assert "not a result folder" in shown[0]
    assert viewer.flux_combo.count() == 0
    viewer.close()


def _wait_for_rerun(viewer, timeout: float = 300.0) -> None:
    """Pump the event loop until the re-run process of the viewer has ended."""
    deadline = time.monotonic() + timeout
    while viewer.running:
        if time.monotonic() > deadline:
            raise AssertionError(f"re-run still running after {timeout:.0f} s:\n"
                                 + viewer.log.toPlainText())
        QApplication.processEvents()
        time.sleep(0.02)
    _wait_for_worker(viewer)


def test_run_viewer_edit_and_rerun(app, tmp_path):
    """Change a u* threshold in the viewer, save it to the site file and run
    L3.3 again in a diive fluxchain run process."""
    from pathlib import Path
    from diive.configs.exampledata import DIR_PATH
    from diive.flux.postprocessingchain.site import read_site_file, run_site
    from diive.gui.runviewer import RunViewer
    files = Path(DIR_PATH) / "exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv"
    site = tmp_path / "CH-AWS.toml"
    site.write_text(_RUN_SITE.format(pattern=files.as_posix()), encoding="utf-8")
    result = run_site(site, outdir=tmp_path / "run.diive", until="L3.3", figures=False)

    viewer = RunViewer(result)
    _wait_for_worker(viewer)
    viewer.select_level("L3.3")
    assert viewer.rerun_btn.isEnabled() and viewer.rerun_btn.text() == "Re-run from L3.3"
    assert not viewer.save_btn.isEnabled()
    viewer.edit_setting("ustar_thresholds", "[0.3]")
    assert viewer.save_btn.isEnabled()
    assert viewer.save_edits()
    assert read_site_file(site).fluxes["FC"].config.ustar_thresholds == [0.3]
    _wait_for_worker(viewer)  # the site file is checked again
    assert viewer.rail.card(3)._pill.text() == "out of date"
    assert viewer.rail.card(2)._pill.text() == "saved"
    row = viewer._rows.index("ustar_thresholds")
    assert viewer.settings.item(row, 1).text() == "[0.3]"
    assert "The run used: [0.1]" in viewer.settings.item(row, 1).toolTip()

    # A level after an out-of-date level cannot run again
    viewer.select_level("L4.1")
    assert not viewer.rerun_btn.isEnabled()
    assert "L3.3 is out of date" in viewer.rerun_btn.toolTip()

    # A bad value is not saved
    viewer.select_level("L3.3")
    warnings = []
    import diive.gui.runviewer as runviewer
    orig = runviewer.QMessageBox.warning
    runviewer.QMessageBox.warning = staticmethod(lambda *a, **k: warnings.append(a[2]))
    try:
        viewer.edit_setting("ustar_thresholds", "0.3 0.4")
        assert viewer.save_edits() is False
    finally:
        runviewer.QMessageBox.warning = orig
    assert "not a TOML value" in warnings[0]
    viewer.edit_setting("ustar_thresholds", "[0.3]")

    finished = []
    viewer.runFinished.connect(finished.append)
    assert viewer.rerun()
    assert viewer.running
    _wait_for_rerun(viewer)
    assert "finished" in viewer.log_label.text(), viewer.log.toPlainText()
    assert finished == [True]
    assert viewer.rail.card(3)._pill.text() == "saved"
    assert "0.3" in viewer.summary.text()
    assert "kept" in viewer.summary.text()

    # After the run, the viewer compares with the levels from before the run
    from diive.flux.postprocessingchain.resultview import pair_stats
    assert not viewer.compare_bar.isHidden()
    assert "before the re-run" in viewer.compare_label.text()
    assert any("ustar" in c.key for c in viewer._changes)
    stats = pair_stats(viewer.views[0])
    assert stats.only_other > 0 and stats.only_this == 0  # a higher u* removes more
    assert "only in the other run" in viewer.status.text()
    assert len(viewer.canvas.fig.axes) >= 3
    row = viewer._rows.index("ustar_thresholds")
    assert viewer.settings.item(row, 2).text() == "[0.1]"
    viewer.stop_comparing()
    assert viewer.compare_bar.isHidden()
    assert viewer.settings.columnCount() == 2
    viewer.close()


def _wait_for_viewer(viewer, timeout: float = 120.0) -> None:
    """Pump the event loop until both loaders of the run viewer are idle."""
    deadline = time.monotonic() + timeout
    while viewer._runner.is_busy or viewer._other_runner.is_busy:
        if time.monotonic() > deadline:
            raise AssertionError(f"run viewer still loading after {timeout:.0f} s")
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


def test_run_viewer_compare_folder(app, run_result, tmp_path, monkeypatch):
    """Compare a result folder with a result folder (here: itself)."""
    from diive.gui import runviewer
    viewer = runviewer.RunViewer(run_result, compare=run_result)
    _wait_for_viewer(viewer)
    assert not viewer.compare_bar.isHidden()
    assert "no change in the run record of FC" in viewer.compare_label.text()
    assert not viewer.changes_btn.isEnabled()
    assert viewer.settings.columnCount() == 3
    viewer.select_level("L3.3")
    _wait_for_viewer(viewer)
    assert [v.title for v in viewer.views] == ["Flux after the u* filter, CUT_50"]
    assert viewer.views[0].other is not None
    assert viewer.status.text().startswith("Same records and values")
    assert len(viewer.canvas.fig.axes) == 3  # no heatmap without a difference
    assert viewer.canvas.fig.axes[0].get_title(loc="left") == "Flux after the u* filter, CUT_50"

    shown = []
    monkeypatch.setattr(runviewer.QMessageBox, "warning",
                        lambda *args, **kwargs: shown.append(args[2]))
    assert viewer.compare_with(tmp_path) is False
    assert "not a result folder" in shown[0]
    assert not viewer.compare_bar.isHidden()  # the comparison stays
    viewer.close()


def _wait_for_gui_frame(viewer, timeout: float = 120.0) -> None:
    """Pump the event loop until the run viewer has loaded the data for the GUI."""
    deadline = time.monotonic() + timeout
    while viewer._gui_runner.is_busy:
        if time.monotonic() > deadline:
            raise AssertionError(f"run viewer still loading after {timeout:.0f} s")
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


@pytest.fixture
def keep_site():
    """Put the app-wide site details back after a test that opens a run result."""
    from diive.gui import site
    saved = site.manager.as_dict()
    yield site.manager
    site.manager.load_dict(saved)


def _drag(ax, start: str, end: str) -> None:
    """Drag with the left mouse button over a period of a time series plot."""
    import matplotlib.dates as mdates
    import pandas as pd
    from matplotlib.backend_bases import MouseEvent
    canvas = ax.figure.canvas
    y = ax.bbox.y0 + ax.bbox.height / 2
    x0, x1 = (ax.transData.transform((mdates.date2num(pd.Timestamp(t)), 0))[0]
              for t in (start, end))
    MouseEvent("button_press_event", canvas, x0, y, 1)._process()
    for x in ((x0 + x1) / 2, x1):
        MouseEvent("motion_notify_event", canvas, x, y, 1, buttons=[1])._process()
    MouseEvent("button_release_event", canvas, x1, y, 1)._process()


def test_run_viewer_decisions(app, tmp_path, monkeypatch):
    """Select a period in the plot, save the decision and run the changed levels."""
    from pathlib import Path
    from PySide6.QtWidgets import QMessageBox
    from diive.configs.exampledata import DIR_PATH
    from diive.flux.postprocessingchain.site import read_site_file, run_site
    from diive.gui.runviewer import RunViewer
    from diive.preprocessing.decisions import DecisionLog
    files = Path(DIR_PATH) / "exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv"
    site = tmp_path / "CH-AWS.toml"
    site.write_text(_RUN_SITE.format(pattern=files.as_posix())
                    + '\n[roles]\nconvention = "fluxnet"\n', encoding="utf-8")
    out = run_site(site, outdir=tmp_path / "run.diive", until="L3.3", figures=False)
    viewer = RunViewer(out)
    viewer.resize(1400, 900)
    viewer.show()
    _wait_for_worker(viewer)
    viewer.select_level("L3.3")
    panel = viewer.decisions
    assert panel.isHidden() and panel._selector is None
    viewer.decisions_btn.setChecked(True)
    assert not panel.isHidden()
    assert panel.variables() == ["FC", "USTAR", "TA_1_1_1", "SW_IN_1_1_1"]
    assert "names no decision file" in panel.file_label.text()
    assert not panel.fields.action_combo.isEnabled()  # only remove for the flux

    # A period with the mouse
    ax = viewer.canvas.fig.axes[0]
    _drag(ax, "2021-07-20 00:05", "2021-07-22 23:50")
    assert (panel.fields.start_edit.text(), panel.fields.end_edit.text()) == (
        "2021-07-20", "2021-07-22")
    assert "144 record(s) of FC" in panel.note.text()
    assert len(ax.patches) >= 1

    # No reason, or No to the new file: nothing is written
    asked = []
    answer = [QMessageBox.StandardButton.No]
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or answer[0])
    assert not panel.save()
    assert "reason is required" in panel.note.text() and not asked
    panel.fields.reason_edit.setText("window dirty")
    panel.fields.author_edit.setText("XY")
    assert not panel.save()
    assert "decisions.toml" in asked[0]
    assert not (tmp_path / "decisions.toml").exists()
    assert read_site_file(site).decisions is None

    ax.set_xlim(ax.get_xlim()[0] + 5, ax.get_xlim()[1])
    zoom = ax.get_xlim()
    answer[0] = QMessageBox.StandardButton.Yes
    assert panel.save()
    _wait_for_worker(viewer)
    path = read_site_file(site).decisions
    (d,) = DecisionLog.read(path).decisions
    assert (d.variable, d.action, d.start, d.end, d.reason, d.author) == (
        "FC", "remove", "2021-07-20", "2021-07-22", "window dirty", "XY")
    assert panel.table.rowCount() == 1 and not panel.table.isHidden()
    assert viewer.canvas.fig.axes[0] is ax and ax.get_xlim() == zoom  # the zoom stays
    # Only the levels that need the decision are out of date
    assert [viewer.rail.card(i)._pill.text() for i in range(4)] == [
        "saved", "saved", "out of date", "out of date"]

    # A driver: the plot shows it, and set_value is possible
    panel.variable_combo.setCurrentIndex(2)
    assert viewer.canvas.fig.axes[0].get_title(loc="left") == "Input: TA_1_1_1"
    assert panel.fields.action_combo.isEnabled()
    panel.select_period("2021-07-02", "03.07.2021")
    assert "not a valid date" in panel.note.text()
    panel.show_flux()
    assert "u* filter" in viewer.canvas.fig.axes[0].get_title(loc="left")

    # Run again: from L3.2
    assert viewer.run_changed()
    assert not panel.run_btn.isEnabled()
    _wait_for_rerun(viewer)
    assert "finished" in viewer.log_label.text(), viewer.log.toPlainText()
    assert "L2 to L3.1 are up to date, runs L3.2 to L3.3" in viewer.log.toPlainText()
    assert [viewer.rail.card(i)._pill.text() for i in range(4)] == ["saved"] * 4
    viewer.select_level("L3.2")
    assert "Manual removals: 1 period(s)" in viewer.summary.text()

    # Remove the decision again
    assert panel.remove(0)
    _wait_for_worker(viewer)
    assert DecisionLog.read(path).decisions == ()
    assert panel.table.isHidden()
    assert viewer.rail.card(2)._pill.text() == "out of date"
    viewer.decisions_btn.setChecked(False)
    assert panel.isHidden() and panel._selector is None
    viewer.close()


def test_run_viewer_open_in_gui(app, run_result, window, monkeypatch, keep_site):
    """Open the data of one level of a run result in the main window."""
    from diive.gui.runviewer import RunViewer
    monkeypatch.setattr(window, "_confirm_discard", lambda action: True)
    viewer = RunViewer(run_result)
    viewer.openInGui.connect(window.open_run_level)
    _wait_for_worker(viewer)
    viewer.select_level("L4.1")  # not saved
    assert not viewer.gui_btn.isEnabled()
    assert viewer.gui_btn.toolTip() == "This level is not saved."
    assert viewer.open_in_gui() is False

    viewer.select_level("L3.2")
    assert viewer.gui_btn.isEnabled() and viewer.gui_btn.text() == "Open L3.2 in the GUI"
    assert viewer.open_in_gui()
    assert not viewer.gui_btn.isEnabled()  # while it loads
    _wait_for_gui_frame(viewer)
    assert viewer.gui_btn.isEnabled()

    # The input and the columns up to L3.2, not the u* filter of L3.3
    added = viewer._data["FC"].added_columns
    columns = set(window._full_data.columns)
    assert set(added["L3.2"]) <= columns
    assert added["L3.3"] and not set(added["L3.3"]) & columns
    assert set(viewer._data["FC"].full_df.columns) <= columns
    assert window._source == "run.diive FC L3.2"
    assert window._project_dir is None  # Ctrl+S does not write into the result folder
    assert keep_site.name == "CH-AWS" and keep_site.utc_offset == 1
    assert window._tabwidget.currentIndex() == 0
    viewer.close()


def test_run_viewer_alone_opens_main_window(app, run_result, keep_site):
    """``diive fluxchain view``: Open in the GUI makes a main window, and a new one
    after the first was closed."""
    from diive.flux.postprocessingchain.resultview import read_result
    from diive.gui.runviewer import _frame_payload, _MainWindowHost
    result = read_result(run_result)
    payload = _frame_payload(result, result.fluxes["FC"], "L3.3")
    host = _MainWindowHost()
    host.open_data(*payload)
    first = host.window
    assert first.isVisible()
    assert first._source == "run.diive FC L3.3"
    assert len(first._full_data) == len(payload[0])
    first.close()
    host.open_data(*payload)
    assert host.window is not first and host.window.isVisible()
    # Free the tabs of the closed window, as _destroy_window does
    first._tabs.clear()
    first._menu_tab_list.clear()
    first._pinned.clear()
    _destroy_window(host.window)


# --------------------------------------------------------------- Review queue tab

_REVIEW_SITE = """
[site]
id = "CH-AWS"
lat = 46.583056
lon = 9.790639
utc_offset = 1

[input]
files = ["{pattern}"]
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"
{decisions}
[input.derived]
VPD_kPa = {{ from = "VPD_EP", factor = 0.1 }}

[init]
nighttime_threshold = 20

[flux.FC]
ustar_thresholds = [0.1]
ustar_labels = ["CUT_50"]
gapfill_main = "mds"
gapfill_rf = false
mds_swin = "SW_IN_1_1_1"
mds_ta = "TA_1_1_1"
mds_vpd = "VPD_kPa"
"""


@pytest.fixture(scope="module")
def review_site(tmp_path_factory):
    """Site file with a decision file and the result folder of a run to L4.1,
    CH-AWS example data."""
    from pathlib import Path
    from diive.configs.exampledata import DIR_PATH
    from diive.flux.postprocessingchain.site import run_site
    from diive.flux.postprocessingchain.sitetemplate import DECISIONS_TEMPLATE
    tmp = tmp_path_factory.mktemp("review")
    files = Path(DIR_PATH) / "exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv"
    site = tmp / "CH-AWS.toml"
    site.write_text(_REVIEW_SITE.format(pattern=files.as_posix(),
                                        decisions='decisions = "decisions.toml"'),
                    encoding="utf-8")
    (tmp / "decisions.toml").write_text(DECISIONS_TEMPLATE, encoding="utf-8")
    out = run_site(site, outdir=tmp / "run.diive", until="L4.1", figures=False)
    return site, out


@pytest.fixture
def review_tab(app, review_site):
    """Review queue tab on the result folder, with an empty decision file."""
    from diive.flux.postprocessingchain.sitetemplate import DECISIONS_TEMPLATE
    from diive.gui.registry import MENU_TAB_CLASSES
    site, out = review_site
    (site.parent / "decisions.toml").write_text(DECISIONS_TEMPLATE, encoding="utf-8")
    tab = MENU_TAB_CLASSES["Review queue"]()
    tab.widget()
    tab.thresholds["qcf_max_rejected"].setValue(0.05)
    assert tab.open_folder(out)
    _wait_for_worker(tab)
    yield tab


def _read_log(review_site):
    from diive.preprocessing.decisions import DecisionLog
    return DecisionLog.read(review_site[0].parent / "decisions.toml")


def test_review_tab_lists_items(review_tab, review_site):
    tab = review_tab
    assert tab.flux_combo.currentText() == "FC"
    assert tab._decision_file == (review_site[0].parent / "decisions.toml").resolve()
    assert not tab.problem.isVisible()
    kinds = [i.kind for i in tab.items]
    assert "long_gap" in kinds and "qcf_rejection" in kinds
    ranks = [i.rank for i in tab.items]
    assert ranks == sorted(ranks, reverse=True)
    assert tab.items_table.rowCount() == len(tab.items)
    assert tab.items_table.currentRow() == 0
    assert tab.items_table.item(0, 0).text() == "open"
    assert tab.start_edit.text() == tab.items[0].start
    # The plot shows the period of the item
    ax = tab.canvas.fig.axes[0]
    assert ax.get_title(loc="left") == "Gap-filled flux, MDS, CUT_50"
    # The period of the item is shaded
    assert len(ax.patches) == 1


def test_review_tab_accept_writes_decision(review_tab, review_site):
    tab = review_tab
    first = tab.items[0]
    # No reason: nothing is written
    assert not tab.accept_item()
    assert "reason is required" in tab.note.text()
    assert _read_log(review_site).decisions == ()
    tab.reason_edit.setText("sonic heating, logbook")
    tab.author_edit.setText("XY")
    assert tab.accept_item()
    (d,) = _read_log(review_site).decisions
    assert (d.variable, d.action, d.start, d.end, d.reason, d.author) == (
        "FC", "remove", first.start, first.end, "sonic heating, logbook", "XY")
    assert tab.item_status(first) == "decided"
    assert tab.items_table.item(0, 0).text() == "decided"
    # The next open item is selected, the reason is cleared
    assert tab.items_table.currentRow() > 0
    assert tab.item_status(tab.items[tab.items_table.currentRow()]) == "open"
    assert tab.reason_edit.text() == ""
    assert tab.decisions_table.rowCount() == 1
    assert "next run" in tab.note.text()
    # The template comments of the file stay
    text = (review_site[0].parent / "decisions.toml").read_text(encoding="utf-8")
    assert text.startswith("# diive decision file")


def test_review_tab_set_value_and_remove(review_tab, review_site):
    tab = review_tab
    item = tab.items[0]
    tab.action_combo.setCurrentText("set_value")
    assert tab.value_edit.isEnabled()
    tab.reason_edit.setText("known offset")
    tab.value_edit.setText("abc")
    assert not tab.accept_item()
    assert _read_log(review_site).decisions == ()
    tab.value_edit.setText("2.5")
    tab.start_edit.setText("2021-07-28 10:00")
    tab.end_edit.setText("2021-07-28 12:00")
    tab.items_table.setCurrentCell(0, 0)
    assert tab.accept_item()
    (d,) = _read_log(review_site).decisions
    assert (d.action, d.value, d.start, d.end) == ("set_value", 2.5, "2021-07-28 10:00",
                                                    "2021-07-28 12:00")
    assert tab.remove_decision(0)
    assert _read_log(review_site).decisions == ()
    assert tab.decisions_table.rowCount() == 0
    assert tab.item_status(item) == "open"
    assert not tab.remove_decision(0)
    assert "no decision 0" in tab.note.text()


def test_review_tab_skip(review_tab):
    tab = review_tab
    first = tab.items[0]
    tab.skip_item()
    assert tab.item_status(first) == "skipped"
    assert tab.items_table.item(0, 0).text() == "skipped"
    assert tab.items_table.currentRow() == 1


def test_review_tab_site_without_decision_file(app, review_site, monkeypatch, tmp_path):
    """The site file names no decision file: choose one, next to the site file."""
    import json
    import shutil
    from diive.configs.exampledata import DIR_PATH
    from diive.gui.registry import MENU_TAB_CLASSES
    from diive.gui.tabs import review as review_mod
    from pathlib import Path
    out = tmp_path / "run.diive"
    shutil.copytree(review_site[1], out)
    site = tmp_path / "CH-AWS.toml"
    files = Path(DIR_PATH) / "exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv"
    site.write_text(_REVIEW_SITE.format(pattern=files.as_posix(), decisions=""),
                    encoding="utf-8")
    # The copied result names the site file of the fixture: point it to this one
    project = out / "project.json"
    manifest = json.loads(project.read_text(encoding="utf-8"))
    manifest["extras"]["diive_run"]["site_file"] = str(site)
    project.write_text(json.dumps(manifest), encoding="utf-8")
    tab = MENU_TAB_CLASSES["Review queue"]()
    tab.widget()
    assert tab.open_folder(out)
    _wait_for_worker(tab)
    assert tab._decision_file is None
    assert not tab.problem.isHidden() and "names no decision file" in tab.problem.text()
    assert not tab.accept_btn.isEnabled()
    warnings = []
    monkeypatch.setattr(review_mod.QMessageBox, "warning",
                        lambda *a, **k: warnings.append(a[2]))
    # Not the copy in the result folder
    assert not tab.use_decision_file(out / "decisions.toml")
    assert warnings and "outside" in warnings[0]
    path = tmp_path / "decisions.toml"
    assert tab.use_decision_file(path)
    assert path.is_file()
    assert "does not name this decision file" in tab.problem.text()
    assert not tab.name_btn.isHidden()
    # Name the decision file in the site file: the other lines stay
    before = site.read_text(encoding="utf-8")
    assert tab.name_in_site_file()
    after = site.read_text(encoding="utf-8")
    assert 'decisions = "decisions.toml"' in after
    assert after.replace('decisions = "decisions.toml"\n', "") == before
    assert tab.problem.isHidden() and tab.name_btn.isHidden()
    assert "now names the decision file" in tab.note.text()
    tab.reason_edit.setText("check")
    assert tab.accept_item()
    from diive.preprocessing.decisions import DecisionLog
    assert len(DecisionLog.read(path).decisions) == 1


def test_review_tab_rerun_calls_run_viewer(review_tab, review_site, monkeypatch):
    from diive.gui import runviewer
    calls = []

    def fake_rerun(viewer):
        calls.append((viewer._result.folder, viewer._level))
        return True

    monkeypatch.setattr(runviewer.RunViewer, "rerun", fake_rerun)
    tab = review_tab
    tab.skip_item()
    assert tab.rerun()
    assert calls == [(review_site[1], "L2")]
    assert "when the run is done" in tab.note.text()
    # A failed run: the tab keeps what it shows
    tab._viewer.runFinished.emit(False)
    assert "run failed" in tab.note.text()
    assert tab._skipped
    # A finished run: the tab reads the result folder again
    tab._viewer.runFinished.emit(True)
    _wait_for_worker(tab)
    assert "run is done" in tab.note.text()
    assert not tab._skipped
    assert tab.items and tab.items_table.item(0, 0).text() == "open"
    tab._viewer.close()


# --- Site setup of the run viewer (diive fluxchain view without a result) ----------------

def _wait_for_setup(setup, timeout: float = 300.0) -> None:
    """Pump the event loop until the site setup has read its input and checked."""
    deadline = time.monotonic() + timeout
    while setup.busy:
        if time.monotonic() > deadline:
            raise AssertionError(f"site setup still busy after {timeout:.0f} s")
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()


def _aws_file():
    from pathlib import Path
    from diive.configs.exampledata import DIR_PATH
    return next(Path(DIR_PATH).glob("exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv"))


def _fill_aws_site(setup) -> None:
    """Fill in the template for the CH-AWS example data, to L3.3."""
    for key, text in (("lat", "46.583056"), ("lon", "9.790639"), ("utc_offset", "1")):
        assert setup.set_site_value(key, text)
    for role, column, unit in (("ta", "TA_1_1_1", None), ("ta_f", "TA_1_1_1", None),
                               ("sw_in", "SW_IN_1_1_1", None), ("sw_in_f", "SW_IN_1_1_1", None),
                               ("vpd_f", "VPD_EP", "hPa")):
        assert setup.set_role(role, column, unit)
    assert setup.set_flux_value("ustar_thresholds", "[0.1]")
    assert setup.set_flux_value("ustar_labels", '["CUT_50"]')
    setup.until_combo.setCurrentIndex(setup.until_combo.findData("L3.3"))


def test_site_setup_new_site_check_and_save(app, tmp_path):
    """Make a new site in the site setup: a check problem is shown next to its
    value, and the saved site file has the values entered and its comments."""
    from diive.flux.postprocessingchain.site import read_site_file
    from diive.gui.runviewer import RunViewer
    viewer = RunViewer(setup_folder=tmp_path / "CH-AWS")
    setup = viewer.setup
    assert viewer.page == "setup"
    assert not setup.body.isEnabled()  # no site file yet
    assert setup.create_site(tmp_path / "CH-AWS", "CH-AWS")
    path = tmp_path / "CH-AWS" / "CH-AWS.toml"
    assert setup.path == path.resolve()
    assert setup.site_edits["id"].text() == "CH-AWS"
    assert setup.site_edits["lat"].text() == ""  # the placeholder nan
    assert setup.flux_combo.currentText() == "FC"
    assert setup.preset_combo.currentData() == "diive"

    assert setup.set_site_value("lat", "146.6")
    assert not setup.set_site_value("lon", "east")  # not a number: not written
    assert "Type a number" in setup.error_text("site.lon")
    setup.add_files([_aws_file()])
    _wait_for_setup(setup)
    assert "FC" in setup.columns and "1,488 records" in setup.preview_label.text()
    assert setup.role_found["ustar"].text() == "USTAR"  # found with the FLUXNET names
    setup.check()
    _wait_for_setup(setup)
    check = setup.check_result
    assert not check.ok
    assert {p.key for p in check.problems} == {"site.lat", "site.lon", "site.utc_offset"}
    assert setup.error_text("site.lat") == "Latitude in decimal degrees, -90 to 90"
    assert setup._errors["site.lat"].isVisibleTo(setup)
    assert "3 problems" in setup.banner.text()

    _fill_aws_site(setup)
    assert setup.dirty
    before = setup.text
    assert not setup.set_flux_value("outlier_sigma_daytime", "abc")  # not a TOML value
    assert setup.text == before
    setup.check()
    _wait_for_setup(setup)
    assert setup.check_result.ok, setup.check_result.text
    assert setup.error_text("site.lat") == ""
    assert "Ready to run" in setup.banner.text()

    # A problem of a flux setting is shown on its row
    assert setup.set_role("ta_f", "")
    setup.until_combo.setCurrentIndex(0)  # all levels: L4.2 needs ta_f
    setup.check()
    _wait_for_setup(setup)
    assert "partition_ta_f is missing" in setup.error_text("flux.FC.partition_ta_f")
    assert "partition_ta_f is missing" in setup.error_text("flux.FC")
    assert setup.set_role("ta_f", "TA_1_1_1")

    assert setup.save()
    assert not setup.dirty
    site = read_site_file(path)
    assert (site.site_id, site.lat, site.lon, site.utc_offset) == ("CH-AWS", 46.583056,
                                                                  9.790639, 1)
    assert site.files == (_aws_file().as_posix(),)
    config = site.fluxes["FC"].config
    assert (config.ustar_thresholds, config.ustar_labels) == ([0.1], ["CUT_50"])
    assert site.roles.entries["vpd_f"].name == "VPD_EP"
    text = path.read_text(encoding="utf-8")
    assert "# Required: latitude in decimal degrees" in text  # comments stay
    assert text.index("[site]") < text.index("[input]") < text.index("[flux.FC]")

    assert setup.add_flux("LE")
    assert setup.flux_combo.currentText() == "LE"
    assert "[flux.LE]" in setup.text and setup.dirty
    assert setup.save()
    viewer.close()


def test_site_setup_from_flux_and_meteo_files(app, tmp_path, monkeypatch):
    """A new site from flux and meteo files: the site file is filled in, and the part of the
    period that the meteo timestamps give is typed into the table of the other formats."""
    import pandas as pd
    from PySide6.QtWidgets import QMessageBox
    from diive.gui.sitesetup import SiteSetup
    raw = pd.read_csv(_aws_file(), dtype=str, keep_default_na=False)
    fluxes, meteo = tmp_path / "eddypro_CH-AWS_fluxnet.csv", tmp_path / "meteo.csv"
    raw.drop(columns="SW_IN_1_1_1").to_csv(fluxes, index=False)
    end = pd.to_datetime(raw["TIMESTAMP_END"], format="%Y%m%d%H%M", errors="coerce")
    pd.DataFrame({"TIME": end.dt.strftime("%Y-%m-%d %H:%M"), "Rg": raw["SW_IN_1_1_1"],
                  "RH": raw["RH_1_1_1"]})[end.notna()].to_csv(meteo, index=False)
    setup = SiteSetup()
    assert setup.sources_table.isHidden() and setup.setup_note.isHidden()
    assert setup.create_site(tmp_path, None, [fluxes, meteo])
    assert setup.busy and not setup.new_btn.isEnabled()
    _wait_for_setup(setup)
    assert setup.path == (tmp_path / "CH-AWS.toml").resolve() and setup.new_btn.isEnabled()
    assert "Missing: timestamp of meteo.csv" in setup.setup_note.text()
    assert not setup.sources_table.isHidden()
    assert [setup.sources_table.item(0, c).text() for c in range(3)] == ["meteo.csv", "", "Rg"]
    assert "timestamp_is" in setup.preview_label.text()  # cannot be read yet
    setup.check()
    _wait_for_setup(setup)
    assert "timestamp_is must be" in setup._errors["input.source"].text()

    setup.sources_table.item(0, 1).setText("end")
    assert 'timestamp_is = "end"\n' in setup.text  # without the comment MISSING
    _wait_for_setup(setup)
    assert "Rg" in setup.columns and "RH" not in setup.columns
    setup.check()
    _wait_for_setup(setup)
    assert setup.check_result.ok, setup.check_result.text
    assert setup._errors["input.source"].text() == ""
    assert setup.set_source_value(0, "columns", "Rg, RH")
    _wait_for_setup(setup)
    assert "RH" in setup.columns

    # The files of the site exist now: a message, and the open site file stays
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[-1]))
    setup.create_site(tmp_path, None, [fluxes])
    _wait_for_setup(setup)
    assert "file(s) exist" in shown[0]
    assert setup.path.name == "CH-AWS.toml" and setup.body.isEnabled()


def test_site_setup_runs_the_site_file(app, tmp_path):
    """Save and run in the site setup runs the chain to L3.3 and shows the result."""
    from diive.gui.runviewer import RunViewer
    viewer = RunViewer(setup_folder=tmp_path)
    setup = viewer.setup
    assert setup.create_site(tmp_path, "CH-AWS")
    setup.add_files([_aws_file()])
    _wait_for_setup(setup)
    _fill_aws_site(setup)
    assert setup.run()
    assert not setup.dirty  # saved before the run
    assert viewer.page == "results" and viewer.running
    assert not setup.run_btn.isEnabled()
    _wait_for_rerun(viewer, timeout=600)
    assert viewer.page == "results"
    assert viewer._result is not None, viewer.log.toPlainText()
    assert viewer._result.folder == tmp_path / "CH-AWS_fluxchain.diive"
    assert viewer._result.fluxes["FC"].saved == ["L2", "L3.1", "L3.2", "L3.3"]
    assert viewer.rail.card(3)._pill.text() == "saved"
    assert setup.run_btn.isEnabled() and not setup.results_btn.isHidden()
    viewer.close()


def test_site_setup_from_result(app, run_result):
    """Site setup of the result page opens the site file of the run."""
    from diive.gui.runviewer import RunViewer
    viewer = RunViewer(run_result)
    _wait_for_worker(viewer)
    assert viewer.page == "results"
    viewer.show_setup()
    setup = viewer.setup
    assert viewer.page == "setup"
    assert str(setup.path) == viewer._result.site_file
    assert setup.site_edits["lat"].text() == "46.583056"
    rows = setup._flux_fields
    assert setup.settings.item(rows.index("ustar_thresholds"), 1).text() == "[0.1]"
    assert setup.settings.item(rows.index("set_storage_to_zero"), 3).text() == "false"
    setup.filter_edit.setText("mds_")
    shown = [f for r, f in enumerate(rows) if f and not setup.settings.isRowHidden(r)]
    assert shown and all(f.startswith("mds_") for f in shown)
    setup.showResults.emit()
    assert viewer.page == "results"
    viewer.close()
