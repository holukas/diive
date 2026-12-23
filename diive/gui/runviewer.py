"""
GUI.RUNVIEWER: VIEWER FOR A RESULT FOLDER OF DIIVE RUN
======================================================

A small window that shows one result folder of ``diive fluxchain run``: the levels of
each flux with their state, the summary and the settings of a level, and its
series as a time series and a date/time heatmap.

The settings table shows the settings of the site file as it is now. A
setting that changed since the run has an amber background, and the levels
that the change makes out of date are marked in the rail. The settings of the
``[flux.*]`` table can be changed in the table and saved to the site file.
**Re-run from** runs ``diive fluxchain run --level`` in a separate process, shows its
console output and then reads the result folder again.

**Decisions** opens a panel for manual decisions
(:class:`~diive.gui.widgets.decision_panel.DecisionPanel`): select a period in the
time series plot, give a reason and save the decision into the decision file of
the site. **Run again** runs the levels that changed.

**Compare with** shows the run next to another run: another result folder, or
this folder before the last re-run (the viewer keeps the levels that it had
loaded). The settings table gets a column with the settings of the other run,
and the plot shows both series and their difference.

**Open in the GUI** gives the input data with the results up to the selected
level to the main window of diive, for all its tabs. With ``diive fluxchain view`` the
viewer opens a main window on first use.

**Site setup** shows the site setup (:mod:`diive.gui.sitesetup`): make a new
site, fill in its site file, check it and run it. Without a result folder the
viewer starts with the site setup, and after the first run it shows the result
folder.

Open it with ``diive fluxchain view [RESULT_FOLDER] [--compare OTHER_FOLDER]`` or with
**File > Open run result** in the main window. The library reads the folder,
checks the site file, writes it and compares the runs
(:mod:`diive.flux.postprocessingchain.resultview`,
:func:`~diive.flux.postprocessingchain.site.set_flux_settings`,
:func:`~diive.flux.postprocessingchain.record.compare_records`). This module
only shows what they give.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QFont, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from diive.gui.widgets.decision_panel import DecisionPanel
from diive.gui.widgets.flux_pipeline_rail import PipelineRail
from diive.gui.widgets.mpl_canvas import MplCanvas
from diive.gui.widgets.tab_chrome import list_header
from diive.gui.widgets.worker import LatestRunner

#: Levels in chain order, with the title of their card in the rail.
STAGES = [('L2', 'Quality flags'), ('L3.1', 'Storage'), ('L3.2', 'Outliers'),
          ('L3.3', 'u* filter'), ('L4.1', 'Gap-filling'), ('L4.2', 'Partitioning')]
_LEVELS = [lv for lv, _ in STAGES]

_INK = '#455A64'
_RED = '#F44336'
_BLUE = '#2196F3'
_MUTED = '#90A4AE'
_GREEN = '#4CAF50'
_LOG_HEIGHT = 200        # largest height of the run output
_CHANGED_BG = '#FFF8E1'  # changed in the site file since the run
_EDITED_BG = '#E3F2FD'   # typed here, not saved yet
_OTHER_BG = '#F3E5F5'    # the other run used another value


@dataclass
class _Other:
    """The run that the viewer compares with.

    ``records`` is ``{flux: record}`` of the other run. ``data`` holds the
    loaded levels by flux name. ``loadable`` is False for the run before a
    re-run: its folder was written again, so only the levels that the viewer
    had loaded are in ``data``.
    """
    label: str
    result: object   # ResultFolder
    records: dict
    data: dict = field(default_factory=dict)
    loadable: bool = True
    errors: dict = field(default_factory=dict)


def _load_payload(result, flux):
    """Load the saved levels of one flux and check the site file (worker thread). Pure."""
    from diive.flux.postprocessingchain.resultview import check_site, load_flux
    data = load_flux(flux)
    return flux.name, data, check_site(result, flux, data)


def _check_payload(result, flux, data):
    """Check the site file again for loaded levels (worker thread). Pure."""
    from diive.flux.postprocessingchain.resultview import check_site
    return flux.name, data, check_site(result, flux, data)


def _load_other_payload(folder: str, flux):
    """Load the saved levels of one flux of the other run (worker thread). Pure."""
    from diive.flux.postprocessingchain.resultview import load_flux
    return folder, flux.name, load_flux(flux)


def _frame_payload(result, flux, level: str):
    """Input data with the results up to ``level``, for the main window (worker thread). Pure."""
    from diive.flux.postprocessingchain.resultview import level_frame
    source = f"{Path(result.folder).name} {flux.name} {level}"
    return level_frame(flux, level), source, dict(result.site)


def _read_records(folder) -> dict:
    """``{flux: record}`` of a result folder, empty if it has no readable record."""
    from diive.flux.postprocessingchain.record import read_records
    try:
        return read_records(folder)
    except (ValueError, KeyError, TypeError, OSError):
        return {}


def _setting_text(value) -> str:
    """A setting value as the site file writes it (TOML)."""
    from diive.flux.postprocessingchain.site import format_setting
    try:
        return format_setting(value)
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=False, default=str)


def _count_text(view) -> str:
    """Record counts of a view, for the line above the plot."""
    from diive.flux.postprocessingchain.resultview import FILLED, REMOVED
    n = int(view.values.notna().sum())
    total = len(view.values)
    text = f"{n:,} of {total:,} records have a value ({n / total:.1%})" if total else "No records"
    if view.reference is not None and view.marks == REMOVED:
        removed = int((view.reference.notna() & view.values.reindex(view.reference.index).isna()).sum())
        text += f" · {removed:,} records removed by this level"
    elif view.reference is not None and view.marks == FILLED:
        filled = int((view.values.notna() & view.reference.reindex(view.values.index).isna()).sum())
        text += f" · {filled:,} records filled"
    return text


def draw_view(fig, view) -> None:
    """Draw one level view: time series (left) and date/time heatmap (right)."""
    import matplotlib.dates as mdates

    import diive as dv
    from diive.core.plotting.styles.format import FormatStyle
    from diive.flux.postprocessingchain.resultview import FILLED, REMOVED
    fig.clear()
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1])
    ax = fig.add_subplot(gs[0, 0])
    hax = fig.add_subplot(gs[0, 1])
    values, ref = view.values, view.reference
    if ref is not None and view.marks == FILLED:
        ax.plot(values.index, values.to_numpy(), color=_BLUE, lw=0.5, label='gap-filled')
        ax.plot(ref.index, ref.to_numpy(), color=_INK, lw=0.5, label='measured')
    else:
        ax.plot(values.index, values.to_numpy(), color=_INK, lw=0.5, label=str(values.name))
        if ref is not None and view.marks == REMOVED:
            gone = ref[ref.notna() & values.reindex(ref.index).isna()]
            ax.scatter(gone.index, gone.to_numpy(), s=4, color=_RED, zorder=3,
                       label=f'removed ({len(gone):,})')
    ax.set_title(view.title, loc='left', fontsize=10)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(labelsize=9)
    ax.grid(True, color='#ECEFF1', lw=0.6)
    ax.legend(loc='upper left', fontsize=8, frameon=False, markerscale=2)
    if values.notna().any():
        # The same text size as the time series next to it
        style = FormatStyle(title='', title_fontsize=10, axlabel_fontsize=9, ticks_fontsize=9)
        dv.plotting.HeatmapDateTime(values).plot(ax=hax, fig=fig, as_image=True,
                                                 format_style=style, cb_labelsize=9,
                                                 cb_digits_after_comma='auto')
    else:
        hax.text(0.5, 0.5, 'No values', ha='center', va='center', transform=hax.transAxes)
        hax.set_axis_off()


def _compare_text(pair, stats) -> str:
    """Record counts of a view pair, for the line above the plot."""
    if pair.this is None:
        return "Only the other run has this series."
    if pair.other is None:
        return "The other run has no such series."
    if stats.same:
        return f"Same records and values in both runs ({stats.n_this:,} records with a value)."
    parts = [f"This run: {stats.n_this:,} records with a value, other run: {stats.n_other:,}"]
    if stats.only_this:
        parts.append(f"{stats.only_this:,} only in this run")
    if stats.only_other:
        parts.append(f"{stats.only_other:,} only in the other run")
    if stats.n_changed:
        parts.append(f"{stats.n_changed:,} with another value "
                     f"(largest difference {stats.max_abs_diff:.4g})")
    return " · ".join(parts)


def draw_compare(fig, pair) -> None:
    """Draw one view in two runs: both series (top left), this run minus the
    other run (bottom left) and the difference as a date/time heatmap (right)."""
    import matplotlib.dates as mdates

    import diive as dv
    from diive.core.plotting.styles.format import FormatStyle
    from diive.flux.postprocessingchain.resultview import align_pair, pair_difference
    fig.clear()
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[2, 1])
    ax = fig.add_subplot(gs[0, 0])
    dax = fig.add_subplot(gs[1, 0], sharex=ax)
    hax = fig.add_subplot(gs[:, 1])
    if pair.other is not None:
        ax.plot(pair.other.index, pair.other.to_numpy(), color=_MUTED, lw=0.5, label='other run')
    if pair.this is not None:
        ax.plot(pair.this.index, pair.this.to_numpy(), color=_BLUE, lw=0.5, label='this run')
    if pair.this is not None and pair.other is not None:
        this, other = align_pair(pair)
        only_this = this[this.notna() & other.isna()]
        only_other = other[other.notna() & this.isna()]
        if len(only_this):
            ax.scatter(only_this.index, only_this.to_numpy(), s=4, color=_GREEN, zorder=3,
                       label=f'only in this run ({len(only_this):,})')
        if len(only_other):
            ax.scatter(only_other.index, only_other.to_numpy(), s=4, color=_RED, zorder=3,
                       label=f'only in the other run ({len(only_other):,})')
    ax.set_title(pair.title, loc='left', fontsize=10)
    ax.legend(loc='upper left', fontsize=8, frameon=False, markerscale=2)
    diff = pair_difference(pair)
    dax.axhline(0, color=_MUTED, lw=0.6)
    dax.plot(diff.index, diff.to_numpy(), color=_INK, lw=0.5)
    dax.set_ylabel('this - other', fontsize=9)
    for a in (ax, dax):
        a.tick_params(labelsize=9)
        a.grid(True, color='#ECEFF1', lw=0.6)
    locator = mdates.AutoDateLocator()
    dax.xaxis.set_major_locator(locator)
    dax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(labelbottom=False)
    if (diff.fillna(0) != 0).any():
        limit = float(diff.abs().max())
        style = FormatStyle(title='This run - other run', title_fontsize=10,
                            axlabel_fontsize=9, ticks_fontsize=9)
        dv.plotting.HeatmapDateTime(diff).plot(ax=hax, fig=fig, as_image=True, cmap='RdBu_r',
                                               vmin=-limit, vmax=limit, format_style=style,
                                               cb_labelsize=9, cb_digits_after_comma='auto')
    else:
        hax.text(0.5, 0.5, 'No record has\nanother value', ha='center', va='center',
                 transform=hax.transAxes)
        hax.set_axis_off()



class _DefaultValueDelegate(QStyledItemDelegate):
    """Paints the default value, grey and italic, in an empty settings cell.

    The default is in the item data (``UserRole``). The cell text stays empty,
    so the editor opens empty and an empty value still means the default.
    """

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)
        default = index.data(Qt.ItemDataRole.UserRole)
        if default and not index.data(Qt.ItemDataRole.DisplayRole):
            painter.save()
            # The table's own font: a stylesheet font is not in option.font.
            font = QFont(option.widget.font() if option.widget is not None else option.font)
            font.setItalic(True)
            painter.setFont(font)
            painter.setPen(QColor(_MUTED))
            painter.drawText(option.rect.adjusted(4, 0, -4, 0),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                             f"default: {default}")
            painter.restore()


class _DecisionView:
    """View of how the Hampel test of Level 3.2 decided.

    The library makes the decision (``level32_decision``) when the view is
    first shown, with the settings that the run used. ``note`` says why there
    is no decision.
    """
    title = "How the outlier test decided (Hampel)"

    def __init__(self, flux, data) -> None:
        self._flux = flux
        self._data = data
        self.decision = None   # HampelDecision
        self.note = ""

    def compute(self) -> None:
        from diive.flux.postprocessingchain.levels.level32 import level32_decision
        try:
            self.decision = level32_decision(self._data, self._flux.settings.get('L3.2'))
        except ValueError as err:
            self.note = str(err)

    def ranges(self) -> list:
        """``[(label, start, end), ...]``: the whole period, then each month."""
        import pandas as pd
        index = self.decision.records.index
        out = [("Whole period", None, None)]
        for month in pd.period_range(index[0], index[-1], freq='M'):
            out.append((month.strftime('%B %Y'), month.start_time, month.end_time))
        return out


def _decision_text(view) -> str:
    """Counts of the decision view, for the line above the plot."""
    dec = view.decision
    if dec is None:
        return f"Cannot show how the outlier test decided: {view.note}"
    rec = dec.records
    tested = int((rec['value'].notna() & ~rec['removed_before']).sum())
    n = int(rec['rejected'].sum())
    text = (f"{n:,} of {tested:,} records rejected by the Hampel test "
            f"({n / tested:.1%}) in {dec.n_iterations} iterations" if tested
            else "No record was tested")
    if dec.agrees_with_saved is False:
        text += (" · This is not the saved flag: the run used a Level 3.2 detector with "
                 "other settings")
    return text + " · Zoom and pan with the toolbar below the plot"


class RunViewer(QMainWindow):
    """Window that shows one result folder of ``diive fluxchain run``, changes the
    settings of its site file, runs levels again and compares with another
    run.

    ``openInGui(frame, source, site)`` gives the data of **Open in the GUI**
    to the main window: the frame, a name for it and the site details of the
    run.

    ``runFinished(ok)`` is emitted when a re-run ends, after the viewer has
    read the result folder again. ``ok`` is True if the run ended with exit
    code 0.

    The window has two pages: the site setup (:class:`~diive.gui.sitesetup.SiteSetup`,
    opened with ``site_file`` or ``setup_folder``, or without a result folder)
    and the result view. **Save and run** of the site setup runs the site file
    with :meth:`run_site_file` and then shows its result folder.
    """

    openInGui = Signal(object, str, dict)  # noqa: N815 (Qt signal name)
    runFinished = Signal(bool)  # noqa: N815 (Qt signal name)

    def __init__(self, folder=None, parent: QWidget | None = None, compare=None,
                 site_file=None, setup_folder=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("diive run viewer")
        self.resize(1400, 900)
        self._result = None      # ResultFolder
        self._data = {}          # {flux name: FluxLevelData}, loaded on demand
        self._checks = {}        # {flux name: SiteCheck}
        self._edits = {}         # {flux name: {setting: typed text}}, not saved yet
        self._rows = []          # setting name of each row of the settings table
        self._filling = False    # True while the settings table is filled
        self._level = 'L2'
        self._views = []
        self._process = None     # QProcess of a running re-run
        self._run_folder = None  # result folder that the running run writes
        self._other = None       # _Other: the run to compare with
        self._before = None      # _Other: this run before the running re-run
        self._changes = []       # RecordChange of the selected flux against the other run
        self._other_pending = None  # flux name that the other runner loads
        self._pair_note = ""     # why a compared view has no series of the other run
        self._runner = LatestRunner(self)
        self._runner.done.connect(self._on_loaded)
        self._runner.failed.connect(self._on_load_failed)
        self._other_runner = LatestRunner(self)
        self._other_runner.done.connect(self._on_other_loaded)
        self._other_runner.failed.connect(self._on_other_failed)
        self._gui_pending = None  # level that the GUI runner loads
        self._gui_runner = LatestRunner(self)
        self._gui_runner.done.connect(self._on_frame_loaded)
        self._gui_runner.failed.connect(self._on_frame_failed)

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 8)

        top = QHBoxLayout()
        self.title = QLabel("No result folder")
        self.title.setStyleSheet("font-weight: bold; font-size: 15px;")
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(QLabel("Flux"))
        self.flux_combo = QComboBox()
        self.flux_combo.setMinimumWidth(120)
        self.flux_combo.currentTextChanged.connect(self._on_flux_changed)
        top.addWidget(self.flux_combo)
        self.report_btn = QPushButton("Open report")
        self.report_btn.setToolTip("Open report.html of this run in the web browser")
        self.report_btn.clicked.connect(self._open_report)
        top.addWidget(self.report_btn)
        self.compare_btn = QPushButton("Compare with...")
        self.compare_btn.setToolTip("Show this run next to the run in another result folder")
        self.compare_btn.clicked.connect(self._choose_compare)
        top.addWidget(self.compare_btn)
        open_btn = QPushButton("Open folder...")
        open_btn.clicked.connect(self._choose_folder)
        top.addWidget(open_btn)
        setup_btn = QPushButton("Site setup")
        setup_btn.setToolTip("Show the site file of this run in the site setup, or set up "
                             "a new site")
        setup_btn.clicked.connect(self.show_setup)
        top.addWidget(setup_btn)
        outer.addLayout(top)

        self.info = QLabel("")
        self.info.setStyleSheet(f"color: {_MUTED};")
        self.info.setWordWrap(True)
        outer.addWidget(self.info)

        compare_row = QHBoxLayout()
        compare_row.setContentsMargins(0, 0, 0, 0)
        self.compare_label = QLabel("")
        self.compare_label.setWordWrap(True)
        self.compare_label.setTextFormat(Qt.TextFormat.PlainText)
        compare_row.addWidget(self.compare_label, stretch=1)
        self.changes_btn = QPushButton("Show changes")
        self.changes_btn.setToolTip("List what changed in the run record of this flux")
        self.changes_btn.clicked.connect(self._show_changes)
        compare_row.addWidget(self.changes_btn)
        stop_compare = QPushButton("Stop comparing")
        stop_compare.clicked.connect(self.stop_comparing)
        compare_row.addWidget(stop_compare)
        self.compare_bar = QWidget()
        self.compare_bar.setLayout(compare_row)
        self.compare_bar.setVisible(False)
        outer.addWidget(self.compare_bar)

        self.rail = PipelineRail(STAGES)
        self.rail.selected.connect(self._on_stage_selected)
        outer.addWidget(self.rail)

        split = QSplitter()
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        lv.addWidget(list_header("Summary", "from the run record"))
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lv.addWidget(self.summary)
        lv.addWidget(list_header("Settings", "site file now, amber: changed since the run"))
        self.problem = QLabel("")
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet(f"color: {_RED};")
        self.problem.setVisible(False)
        lv.addWidget(self.problem)
        self.settings = QTableWidget(0, 2)
        self.settings.setHorizontalHeaderLabels(["Setting", "Value"])
        self.settings.verticalHeader().setVisible(False)
        self.settings.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                      | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.settings.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents)
        self.settings.horizontalHeader().setStretchLastSection(True)
        self.settings.itemChanged.connect(self._on_setting_edited)
        self._default_delegate = _DefaultValueDelegate(self.settings)
        self.settings.setItemDelegateForColumn(1, self._default_delegate)
        lv.addWidget(self.settings, stretch=1)
        buttons = QHBoxLayout()
        self.save_btn = QPushButton("Save to site file")
        self.save_btn.setToolTip("Write the changed values into the [flux] table of the site file")
        self.save_btn.clicked.connect(self.save_edits)
        buttons.addWidget(self.save_btn)
        self.discard_btn = QPushButton("Discard")
        self.discard_btn.clicked.connect(self._discard_edits)
        buttons.addWidget(self.discard_btn)
        buttons.addStretch(1)
        self.rerun_btn = QPushButton("Re-run from L2")
        self.rerun_btn.clicked.connect(self.rerun)
        buttons.addWidget(self.rerun_btn)
        lv.addLayout(buttons)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show"))
        self.view_combo = QComboBox()
        self.view_combo.setMinimumWidth(320)
        self.view_combo.currentIndexChanged.connect(self._on_view_selected)
        row.addWidget(self.view_combo)
        self.range_combo = QComboBox()
        self.range_combo.setToolTip("Period to show. Zoom and pan with the toolbar below the plot.")
        self.range_combo.currentIndexChanged.connect(self._on_range_changed)
        self.range_combo.setVisible(False)
        row.addWidget(self.range_combo)
        row.addStretch(1)
        self.decisions_btn = QPushButton("Decisions")
        self.decisions_btn.setCheckable(True)
        self.decisions_btn.setToolTip("Remove a bad period: select it in the time series plot, "
                                      "give a reason and run the chain again")
        self.decisions_btn.toggled.connect(self._on_decisions_toggled)
        row.addWidget(self.decisions_btn)
        self.gui_btn = QPushButton("Open L2 in the GUI")
        self.gui_btn.clicked.connect(self.open_in_gui)
        row.addWidget(self.gui_btn)
        rv.addLayout(row)
        self.status = QLabel("")
        self.status.setStyleSheet(f"color: {_MUTED};")
        rv.addWidget(self.status)
        self.canvas = MplCanvas()
        self.canvas.setMinimumHeight(300)  # with the decision panel and the output open
        rv.addWidget(self.canvas, stretch=1)
        self.decisions = DecisionPanel()
        self.decisions.changed.connect(self._on_decisions_changed)
        self.decisions.runRequested.connect(self.run_changed)
        self.decisions.variableChanged.connect(self._on_decision_variable)
        self.decisions.setVisible(False)
        rv.addWidget(self.decisions)
        log_row = QHBoxLayout()
        self.log_label = QLabel("<b>Run</b>")
        log_row.addWidget(self.log_label)
        log_row.addStretch(1)
        self.stop_btn = QPushButton("Stop run")
        self.stop_btn.clicked.connect(self._stop_run)
        log_row.addWidget(self.stop_btn)
        self.hide_log_btn = QPushButton("Hide output")
        self.hide_log_btn.clicked.connect(self._hide_log)
        log_row.addWidget(self.hide_log_btn)
        self.log_header = QWidget()
        self.log_header.setLayout(log_row)
        rv.addWidget(self.log_header)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(_LOG_HEIGHT)
        self.log.setFont(QFont("Consolas", 9))
        rv.addWidget(self.log)
        self.log_header.setVisible(False)
        self.log.setVisible(False)
        split.addWidget(right)
        split.setSizes([420, 980])
        outer.addWidget(split, stretch=1)
        from diive.gui.sitesetup import SiteSetup
        self.setup = SiteSetup()
        self.setup.runRequested.connect(self.run_site_file)
        self.setup.showResults.connect(self.show_results)
        self._pages = QStackedWidget()
        self._pages.addWidget(self.setup)
        self._pages.addWidget(root)
        self.setCentralWidget(self._pages)

        self.report_btn.setEnabled(False)
        self.compare_btn.setEnabled(False)
        self._update_buttons()
        if folder is not None and self.open_folder(folder) and compare is not None:
            self.compare_with(compare)
        if site_file is not None:
            self.setup.open_site(site_file)
        elif setup_folder is not None:
            self.setup.set_folder(setup_folder)

    # --- folder and flux -------------------------------------------------
    def open_folder(self, folder, keep_compare: bool = False) -> bool:
        """Show the result folder ``folder``. Returns False if it cannot be
        read. The comparison stops, except with ``keep_compare=True``."""
        from diive.flux.postprocessingchain.resultview import read_result
        try:
            result = read_result(folder)
        except (ValueError, OSError) as err:
            QMessageBox.warning(self, "Open run result", str(err))
            return False
        self._runner.cancel()
        self._gui_runner.cancel()
        self._gui_pending = None
        self._result = result
        self._data, self._checks, self._edits = {}, {}, {}
        if not keep_compare:
            self._set_other(None, show=False)
        name = result.site_id or Path(result.folder).name
        self.title.setText(f"{name}  ·  {result.folder}")
        self.setWindowTitle(f"{name} - diive run viewer")
        self.report_btn.setEnabled(result.report is not None)
        self.flux_combo.blockSignals(True)
        self.flux_combo.clear()
        self.flux_combo.addItems(list(result.fluxes))
        self.flux_combo.blockSignals(False)
        self._on_flux_changed(self.flux_combo.currentText())
        self.setup.set_results_available(True)
        self.show_results()
        if result.unfinished:
            QMessageBox.warning(self, "The last run did not finish", result.unfinished)
        return True

    # --- pages -----------------------------------------------------------
    @property
    def page(self) -> str:
        """The page shown: ``'setup'`` or ``'results'``."""
        return 'setup' if self._pages.currentWidget() is self.setup else 'results'

    def show_results(self) -> None:
        """Show the result page."""
        self._pages.setCurrentIndex(1)

    def show_setup(self) -> None:
        """Show the site setup, with the site file of the result folder if
        the setup has no site file open."""
        site_file = self._result.site_file if self._result is not None else None
        if self.setup.path is None and site_file and Path(site_file).is_file():
            self.setup.open_site(site_file)
        self._pages.setCurrentIndex(0)

    def _choose_folder(self) -> None:
        start = str(self._result.folder.parent) if self._result else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Open run result", start)
        if folder:
            self.open_folder(folder)

    def _open_report(self) -> None:
        if self._result is not None and self._result.report is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._result.report)))

    def _flux(self):
        if self._result is None:
            return None
        return self._result.fluxes.get(self.flux_combo.currentText())

    def _on_flux_changed(self, name: str) -> None:
        flux = self._flux()
        if flux is None:
            return
        self._update_info(flux)
        # The first saved level, else the first level
        self._level = flux.saved[0] if flux.saved else _LEVELS[0]
        if name not in self._data and flux.saved:
            self._runner.submit(_load_payload, self._result, flux)
        elif name in self._data:
            self._runner.submit(_check_payload, self._result, flux, self._data[name])
        self._update_compare_bar()
        self._update_rail()
        self._show_level()

    def _update_info(self, flux) -> None:
        from diive import __version__
        parts = []
        if self._result.started:
            parts.append(f"Run started {self._result.started}")
        if flux.diive_version:
            parts.append(f"saved with diive {flux.diive_version}")
            if flux.diive_version != __version__:
                parts.append(f"<span style='color:{_RED}'>this is diive {__version__}</span>")
        if self._result.site_file:
            parts.append(f"site file {self._result.site_file}")
        self.info.setText(" · ".join(parts))

    def _update_rail(self) -> None:
        flux = self._flux()
        if flux is None:
            return
        check = self._checks.get(flux.name)
        stale = set(check.out_of_date) if check else set()
        for i, level in enumerate(_LEVELS):
            card = self.rail.card(i)
            if level in stale:
                card.set_status('out of date', 'warn')
            elif level in flux.saved:
                card.set_status('saved', 'set')
            else:
                card.set_status('not saved', 'off')
            card.set_reached(level in flux.saved)

    # --- level -----------------------------------------------------------
    def _on_stage_selected(self, idx: int) -> None:
        self._level = _LEVELS[idx]
        self._show_level()

    def _show_level(self) -> None:
        flux = self._flux()
        if flux is None:
            return
        level = self._level
        self._update_decisions()
        self.rail.set_selected(_LEVELS.index(level))
        saved = level in flux.saved
        if saved:
            text = flux.summary.get(level) or "No summary in the run record."
        else:
            text = "This level is not saved in this result folder."
        other = self._other_flux()
        if self._other is not None:
            if other is None:
                text += f"\n\nOther run: it has no flux {flux.name}."
            elif level in other.saved:
                text += ("\n\nOther run: "
                         + (other.summary.get(level) or "No summary in the run record."))
            else:
                text += "\n\nOther run: this level is not saved."
        self.summary.setText(text)
        self._fill_settings()
        data = self._data.get(flux.name)
        if not saved:
            self._set_views([], "")
        elif data is None:
            self._set_views([], "Loading the saved levels...")
        elif self._other is not None:
            self._show_pairs(flux, data, other)
        else:
            from diive.flux.postprocessingchain.resultview import level_views
            views = level_views(data, level)
            if level == 'L3.2' and views:
                # First: how the outlier test decided, to tune its settings.
                views = [_DecisionView(flux, data)] + views
            self._set_views(views, "")
        self._update_buttons()

    def _show_pairs(self, flux, data, other) -> None:
        """Views of the selected level in this run and the other run."""
        from diive.flux.postprocessingchain.resultview import compare_views
        note = ""
        if other is None:
            note = f"The other run has no flux {flux.name}."
        elif flux.name in self._other.errors:
            note = f"Cannot load the other run: {self._other.errors[flux.name]}"
        elif flux.name not in self._other.data:
            if self._other.loadable and other.saved:
                if self._other_pending != flux.name:
                    self._other_pending = flux.name
                    self._other_runner.submit(_load_other_payload,
                                              str(self._other.result.folder), other)
                self._set_views([], "Loading the other run...")
                return
            note = ("The viewer had not loaded this flux before the re-run, so there are "
                    "no data to compare." if not self._other.loadable
                    else "The other run has no saved level of this flux.")
        elif self._level not in other.saved:
            note = "The other run did not save this level."
        self._pair_note = note
        self._set_views(compare_views(data, self._other.data.get(flux.name), self._level), note)

    def _set_views(self, views: list, message: str) -> None:
        self._views = views
        self.range_combo.setVisible(False)
        self.range_combo.blockSignals(True)
        self.range_combo.clear()
        self.range_combo.blockSignals(False)
        self.canvas.auto_layout = True
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        self.view_combo.addItems([v.title for v in views])
        self.view_combo.blockSignals(False)
        if views:
            self._on_view_changed(0)
        else:
            self.status.setText(message)
            self.canvas.fig.clear()
            self._draw(plot=False)

    def _on_view_selected(self, idx: int) -> None:
        """The user selected another series of the level."""
        self.decisions.show_flux()  # not a driver any more
        self._on_view_changed(idx)

    def _on_view_changed(self, idx: int) -> None:
        if not 0 <= idx < len(self._views):
            return
        from diive.flux.postprocessingchain.resultview import ViewPair, driver_view, pair_stats
        view = self._views[idx]
        if self.decisions_btn.isChecked() and self.decisions.is_driver:
            view = driver_view(self._data[self._flux().name], self.decisions.variable)
        self.range_combo.setVisible(isinstance(view, _DecisionView))
        self.canvas.auto_layout = not isinstance(view, _DecisionView)
        if isinstance(view, _DecisionView):
            self._show_decision(view)
            return
        if isinstance(view, ViewPair):
            self.status.setText(self._pair_note if view.other is None and self._pair_note
                                else _compare_text(view, pair_stats(view)))
        else:
            self.status.setText(_count_text(view))
        try:
            if isinstance(view, ViewPair):
                draw_compare(self.canvas.fig, view)
            else:
                draw_view(self.canvas.fig, view)
        except Exception as err:  # show the error instead of a stale figure
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot()
            ax.text(0.5, 0.5, f"Cannot plot:\n{err}", ha='center', va='center',
                    wrap=True, transform=ax.transAxes)
            ax.set_axis_off()
            self._draw(plot=False)
            return
        self._draw()

    def _draw(self, plot: bool = True) -> None:
        """Draw the canvas, with the period selection of the decision panel.
        ``plot`` is False without a time series."""
        axes = self.canvas.fig.axes
        self.decisions.attach(axes[0] if plot and axes and self.decisions_btn.isChecked()
                              else None)
        self.canvas.draw()

    # --- decisions -------------------------------------------------------
    def _on_decisions_toggled(self, on: bool) -> None:
        self.decisions.setVisible(on)
        self.decisions_btn.setText("Close decisions" if on else "Decisions")
        self.log.setMaximumHeight(_LOG_HEIGHT // 2 if on else _LOG_HEIGHT)
        if on:
            self._update_decisions()
            self.decisions.say("Drag over a period in the time series plot, then give a reason.")
        self._on_view_changed(self.view_combo.currentIndex())

    def _update_decisions(self) -> None:
        """Give the selected flux to the decision panel, if it is open."""
        flux = self._flux()
        if flux is None or not self.decisions_btn.isChecked():
            return
        self.decisions.set_flux(self._result.site_file, flux.name, self._data.get(flux.name))
        self.decisions.set_run_block(self._run_block())

    def _on_decisions_changed(self) -> None:
        """The decision file changed: mark the levels that are out of date."""
        self._recheck()

    def _on_decision_variable(self, _name: str) -> None:
        self._on_view_changed(self.view_combo.currentIndex())

    def _show_decision(self, view) -> None:
        """Draw how the Hampel test of Level 3.2 decided, for the selected period."""
        if view.decision is None and not view.note:
            view.compute()
        if view.decision is not None and self.range_combo.count() == 0:
            self.range_combo.blockSignals(True)
            self.range_combo.addItems([label for label, _, _ in view.ranges()])
            self.range_combo.blockSignals(False)
        self.status.setText(_decision_text(view))
        self.canvas.reset_layout()
        try:
            if view.decision is None:
                raise ValueError(view.note)
            ranges = view.ranges()
            _, start, end = ranges[min(max(self.range_combo.currentIndex(), 0), len(ranges) - 1)]
            view.decision.plot(fig=self.canvas.fig, start=start, end=end)
        except Exception as err:  # show the error instead of a stale figure
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot()
            ax.text(0.5, 0.5, f"Cannot plot:\n{err}", ha='center', va='center',
                    wrap=True, transform=ax.transAxes)
            ax.set_axis_off()
            self._draw(plot=False)
            return
        self._draw()

    def _on_range_changed(self, idx: int) -> None:
        view = self._views[self.view_combo.currentIndex()] if self._views else None
        if idx >= 0 and isinstance(view, _DecisionView):
            self._show_decision(view)

    # --- settings --------------------------------------------------------
    def _fill_settings(self) -> None:
        """Settings of the selected level: the site file now if it could be
        checked, else the settings of the run."""
        from diive.flux.postprocessingchain.run_chain import config_fields_by_level
        from diive.flux.postprocessingchain.settingdefaults import setting_defaults
        flux = self._flux()
        level = self._level
        check = self._checks.get(flux.name)
        ran = flux.settings.get(level) or {}
        now = check.settings.get(level) if check and check.settings else None
        values = now if now is not None else ran
        changed = set(check.changed.get(level, [])) if check else set()
        editable = set(config_fields_by_level().get(level, ())) if self._can_edit() else set()
        edits = self._edits.get(flux.name, {})
        other_flux = self._other_flux()
        other = (other_flux.settings.get(level) or {}) if other_flux is not None else None
        # Other levels too, for the settings that a default depends on (fluxcol).
        known = {}
        for by_level in (flux.settings, check.settings if check and check.settings else {}):
            for level_settings in by_level.values():
                known.update(level_settings or {})
        defaults = setting_defaults({**known, **values})
        self.problem.setText(check.problem if check and check.problem else "")
        self.problem.setVisible(bool(check and check.problem))
        self._filling = True
        try:
            self._rows = list(values) + [k for k in ran if k not in values]
            if other is not None:
                self._rows += [k for k in other if k not in self._rows]
            self.settings.setColumnCount(2 if self._other is None else 3)
            self.settings.setHorizontalHeaderLabels(
                ["Setting", "Value"] + ([] if self._other is None else ["Other run"]))
            for col in range(1, self.settings.columnCount()):
                self.settings.horizontalHeader().setSectionResizeMode(
                    col, QHeaderView.ResizeMode.Stretch)
            self.settings.setRowCount(len(self._rows))
            for row, key in enumerate(self._rows):
                name = QTableWidgetItem(str(key))
                name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
                text = edits.get(key, _setting_text(values.get(key)))
                item = QTableWidgetItem(text)
                tips = []
                if key in defaults and not text:
                    item.setData(Qt.ItemDataRole.UserRole, defaults[key])
                    tips.append(f"Not set: the run uses the default, {defaults[key]}.")
                if key in editable:
                    tips.append("Double-click to change. Empty: the default value.")
                else:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setForeground(QBrush(QColor(_MUTED)))
                    tips.append("Change this in [site], [init], [roles] or the decision file "
                                "of the site file." if level == 'L2' and key not in
                                config_fields_by_level()['L2'] else "Read only.")
                if key in changed:
                    item.setBackground(QBrush(QColor(_CHANGED_BG)))
                    tips.append(f"The run used: {_setting_text(ran.get(key)) or '(not set)'}")
                if key in edits:
                    item.setBackground(QBrush(QColor(_EDITED_BG)))
                    tips.append("Not saved yet.")
                item.setToolTip("\n".join(tips))
                self.settings.setItem(row, 0, name)
                self.settings.setItem(row, 1, item)
                if self._other is not None:
                    self.settings.setItem(row, 2, self._other_item(key, ran, other))
        finally:
            self._filling = False

    @staticmethod
    def _other_item(key, ran: dict, other: dict | None) -> QTableWidgetItem:
        """Cell with the value that the other run used for ``key``."""
        if other is None:
            item = QTableWidgetItem("")
            item.setToolTip("The other run has no such flux.")
        else:
            item = QTableWidgetItem(_setting_text(other[key]) if key in other else "")
            if other.get(key) != ran.get(key):
                item.setBackground(QBrush(QColor(_OTHER_BG)))
                item.setToolTip(f"This run used: {_setting_text(ran.get(key)) or '(not set)'}")
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        return item

    def _can_edit(self) -> bool:
        site_file = self._result.site_file if self._result else None
        return bool(site_file) and Path(site_file).is_file() and self._process is None

    def _on_setting_edited(self, item) -> None:
        if self._filling or item.column() != 1:
            return
        flux = self._flux()
        key = self._rows[item.row()]
        self._edits.setdefault(flux.name, {})[key] = item.text()
        self._filling = True
        try:
            item.setBackground(QBrush(QColor(_EDITED_BG)))
        finally:
            self._filling = False
        self._update_buttons()

    def edit_setting(self, key: str, text: str) -> None:
        """Type ``text`` as the value of ``key`` in the settings table."""
        self.settings.item(self._rows.index(key), 1).setText(text)

    def _discard_edits(self) -> None:
        self._edits = {}
        self._fill_settings()
        self._update_buttons()

    def save_edits(self) -> bool:
        """Write the typed values into the site file. Returns False on an error."""
        from diive.flux.postprocessingchain.site import parse_setting, set_flux_settings
        pending = {name: edits for name, edits in self._edits.items() if edits}
        if not pending:
            return True
        try:
            parsed = {name: {key: parse_setting(text) for key, text in edits.items()}
                      for name, edits in pending.items()}
            for name, values in parsed.items():
                set_flux_settings(self._result.site_file, name, values)
                self._edits.pop(name, None)
        except (ValueError, OSError) as err:
            QMessageBox.warning(self, "Save to site file", str(err))
            self._update_buttons()
            return False
        self._recheck()
        return True

    def _recheck(self) -> None:
        """Check the site file again for the loaded levels of the selected flux."""
        flux = self._flux()
        data = self._data.get(flux.name) if flux else None
        if data is not None:
            self._runner.submit(_check_payload, self._result, flux, data)
        self._fill_settings()
        self._update_buttons()

    # --- compare ---------------------------------------------------------
    def _other_flux(self):
        """The selected flux in the other run, None if not comparing or the
        other run has no such flux."""
        if self._other is None:
            return None
        return self._other.result.fluxes.get(self.flux_combo.currentText())

    def compare_with(self, folder) -> bool:
        """Compare with the run in the result folder ``folder``. Returns False
        if it cannot be read."""
        from diive.flux.postprocessingchain.resultview import read_result
        try:
            result = read_result(folder)
        except (ValueError, OSError) as err:
            QMessageBox.warning(self, "Compare with", str(err))
            return False
        self._set_other(_Other(label=str(result.folder), result=result,
                               records=_read_records(result.folder)))
        return True

    def _choose_compare(self) -> None:
        start = str(self._result.folder.parent) if self._result else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Compare with run result", start)
        if folder:
            self.compare_with(folder)

    def stop_comparing(self) -> None:
        """Show this run alone again."""
        self._set_other(None)

    def _set_other(self, other: _Other | None, show: bool = True) -> None:
        self._other_runner.cancel()
        self._other_pending = None
        self._other = other
        self._update_compare_bar()
        if show:
            self._show_level()

    def _update_compare_bar(self) -> None:
        """Text of the compare bar, and the changes of the run record of the selected flux."""
        from diive.flux.postprocessingchain.record import compare_records
        other = self._other
        self.compare_bar.setVisible(other is not None)
        self.compare_btn.setEnabled(self._result is not None)
        if other is None or self._result is None:
            self._changes = []
            return
        name = self.flux_combo.currentText()
        this = _read_records(self._result.folder)
        if name in this and name in other.records:
            self._changes = [c for c in compare_records(other.records, this) if c.flux == name]
            found = (f"{len(self._changes)} changes in the run record of {name}"
                     if self._changes else f"no change in the run record of {name}")
        else:
            self._changes = []
            found = f"no run record of {name} to compare"
        self.compare_label.setText(f"Comparing with {other.label}: {found}.")
        self.changes_btn.setEnabled(bool(self._changes))

    def _show_changes(self) -> None:
        from diive.flux.postprocessingchain.record import format_changes
        box = QMessageBox(self)
        box.setWindowTitle("Changes")
        box.setText(f"Changes from {self._other.label} to this run "
                    f"({len(self._changes)}). Missing values are shown as "
                    "'default' (settings) or 'missing'.")
        box.setDetailedText(format_changes(self._changes))
        box.exec()

    def _on_other_loaded(self, payload) -> None:
        folder, name, data = payload
        if self._other is None or str(self._other.result.folder) != folder:
            return
        self._other.data[name] = data
        self._other_pending = None
        if name == self.flux_combo.currentText():
            self._show_level()

    def _on_other_failed(self, message: str) -> None:
        if self._other is not None and self._other_pending:
            self._other.errors[self._other_pending] = message
        self._other_pending = None
        self._show_level()

    # --- re-run ----------------------------------------------------------
    def _run_block(self) -> str | None:
        """Why the chain cannot run now, None if it can."""
        if getattr(sys, 'frozen', False):
            return "In the packaged app, run diive fluxchain run from the command line."
        if self._result is None or not self._can_edit():
            return ("A run is running." if self._process is not None
                    else "The site file of the run is not found.")
        return None

    def _rerun_block(self) -> str | None:
        """Why the selected level cannot run again now, None if it can."""
        block = self._run_block()
        if block is not None:
            return block
        flux = self._flux()
        level = self._level
        i = _LEVELS.index(level)
        if i > 0 and not any(lv in flux.saved for lv in _LEVELS[:i]):
            return f"No level before {level} is saved."
        check = self._checks.get(flux.name)
        if check is not None:
            earlier = [lv for lv in check.out_of_date if _LEVELS.index(lv) < i]
            if earlier:
                return f"{earlier[0]} is out of date. Re-run from {earlier[0]} first."
        return None

    def _update_buttons(self) -> None:
        flux = self._flux()
        edits = bool(flux and self._edits.get(flux.name))
        self.save_btn.setEnabled(edits and self._process is None)
        self.discard_btn.setEnabled(edits)
        self.rerun_btn.setText(f"Re-run from {self._level}")
        block = self._rerun_block() if flux else "No result folder."
        self.rerun_btn.setEnabled(block is None)
        self.rerun_btn.setToolTip(block or (
            f"Save the changes, then run {self._level} and the later levels again "
            f"(diive fluxchain run --level {self._level})."))
        self.decisions_btn.setEnabled(flux is not None)
        self.decisions.set_run_block(self._run_block())
        self.gui_btn.setText(f"Open {self._level} in the GUI")
        gui_block = self._gui_block()
        self.gui_btn.setEnabled(gui_block is None)
        self.gui_btn.setToolTip(gui_block or (
            f"Open the input data with the results up to {self._level} of "
            f"{flux.name} in the main window of diive."))

    def _gui_block(self) -> str | None:
        """Why the selected level cannot open in the GUI now, None if it can."""
        flux = self._flux()
        if flux is None:
            return "No result folder."
        if self._level not in flux.saved:
            return "This level is not saved."
        if self._process is not None:
            return "A run is running."
        if self._gui_pending is not None:
            return f"Loading {self._gui_pending} for the GUI..."
        return None

    def open_in_gui(self) -> bool:
        """Load the input data with the results up to the selected level and
        give them to the main window (``openInGui``). Returns False if the
        level cannot open now."""
        if self._gui_block() is not None:
            return False
        self._gui_pending = self._level
        self._gui_runner.submit(_frame_payload, self._result, self._flux(), self._level)
        self._update_buttons()
        return True

    def _on_frame_loaded(self, payload) -> None:
        self._gui_pending = None
        self._update_buttons()
        frame, source, site = payload
        self.openInGui.emit(frame, source, site)

    def _on_frame_failed(self, message: str) -> None:
        self._gui_pending = None
        self._update_buttons()
        QMessageBox.warning(self, "Open in the GUI", f"Cannot load the data: {message}")

    def rerun(self) -> bool:
        """Save the typed values and run the selected level and the later
        levels again in a separate ``diive fluxchain run`` process. Returns False if the
        run did not start."""
        from diive.flux.postprocessingchain.resultview import rerun_args
        if self._rerun_block() is not None or not self.save_edits():
            return False
        return self._start_run(rerun_args(self._result, self._level),
                               f"Run from {self._level}", Path(self._result.folder))

    def run_changed(self) -> bool:
        """Save the typed values and run the levels that changed again, for example
        after a new manual decision. ``diive fluxchain run`` finds the first
        level of each flux. Returns False if the run did not start."""
        from diive.flux.postprocessingchain.resultview import update_args
        if self._run_block() is not None or not self.save_edits():
            return False
        return self._start_run(update_args(self._result), "Run of the changed levels",
                               Path(self._result.folder))

    def run_site_file(self, site_file: str, until: str = '') -> bool:
        """Run all levels of ``site_file`` (until ``until``, ``''``: all) in a
        separate ``diive fluxchain run`` process, into its default result
        folder. The result page shows the output, and then the result folder.
        Returns False if the run did not start."""
        from diive.flux.postprocessingchain.resultview import run_args
        from diive.flux.postprocessingchain.site import result_folder
        if self._process is not None:
            QMessageBox.warning(self, "Run", "A run is running.")
            return False
        if getattr(sys, 'frozen', False):
            QMessageBox.warning(self, "Run", "In the packaged app, run diive fluxchain run "
                                             "from the command line.")
            return False
        if self._result is None:
            self.title.setText(f"Running {Path(site_file).name}")
        self.show_results()
        return self._start_run(run_args(site_file, until or None),
                               f"Run of {Path(site_file).name}", result_folder(site_file))

    def _start_run(self, args: list, label: str, folder: Path) -> bool:
        """Start ``diive *args`` in a separate process that writes the result
        folder ``folder``, and show its output."""
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        for key, value in (('PYTHONIOENCODING', 'utf-8'), ('PYTHONUNBUFFERED', '1'),
                           ('NO_COLOR', '1'), ('COLUMNS', '160')):
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(self._on_process_output)
        process.finished.connect(self._on_process_finished)
        self._process = process
        self.log.clear()
        self.log.appendPlainText("diive " + " ".join(args))
        self.log_label.setText(f"<b>{label}</b> (running)")
        self.log_header.setVisible(True)
        self.log.setVisible(True)
        self.stop_btn.setEnabled(True)
        self.hide_log_btn.setEnabled(False)
        self._run_folder = Path(folder)
        self._before = None
        if self._result is not None and self._same_folder(self._result.folder):
            # The run writes the folder again: keep what is loaded, to compare after the run
            self._before = _Other(
                label=f"this folder before the re-run of {datetime.now():%H:%M}",
                result=self._result, records=_read_records(self._result.folder),
                data=dict(self._data), loadable=False)
        if self._result is not None:
            self._fill_settings()  # read only while the run writes the folder
        self._update_buttons()
        self.setup.set_running(True)
        process.start(sys.executable, ['-m', 'diive', *args])
        return True

    def _same_folder(self, folder) -> bool:
        """True if ``folder`` is the folder that the running run writes."""
        return (self._run_folder is not None
                and Path(folder).resolve() == self._run_folder.resolve())

    def _on_process_output(self) -> None:
        process = self.sender()
        text = bytes(process.readAllStandardOutput()).decode('utf-8', errors='replace')
        self.log.moveCursor(QTextCursor.MoveOperation.End)
        self.log.insertPlainText(text.replace('\r\n', '\n'))
        self.log.moveCursor(QTextCursor.MoveOperation.End)

    def _on_process_finished(self, exit_code: int, _status) -> None:
        process = self.sender()
        if process is not self._process:
            return
        self._on_process_output()
        self._process = None
        process.deleteLater()
        self.stop_btn.setEnabled(False)
        self.hide_log_btn.setEnabled(True)
        ok = exit_code == 0
        self.log_label.setText("<b>Run</b> finished" if ok else
                               f"<b>Run</b> <span style='color:{_RED}'>failed "
                               f"(exit code {exit_code})</span>, see the output")
        before, self._before = self._before, None
        self.decisions.say("" if ok else "The run failed. See the output.", error=not ok)
        self.setup.set_running(False)
        if ok:
            # Compare with the levels from before the run
            self._other_runner.cancel()
            self._other_pending = None
            self._other = before
            if self._result is not None and self._same_folder(self._result.folder):
                self._reload()
            else:  # the first run of a site file, or another site file
                self.open_folder(self._run_folder, keep_compare=before is not None)
        elif self._result is not None:
            self._fill_settings()
            self._update_buttons()
        self.runFinished.emit(ok)

    def _hide_log(self) -> None:
        self.log_header.setVisible(False)
        self.log.setVisible(False)

    def _stop_run(self) -> None:
        if self._process is not None:
            self._process.kill()

    @property
    def running(self) -> bool:
        """True while a re-run is running."""
        return self._process is not None

    def _reload(self) -> None:
        """Read the result folder again, with the same flux and level."""
        name, level = self.flux_combo.currentText(), self._level
        if not self.open_folder(self._result.folder, keep_compare=True):
            return
        idx = self.flux_combo.findText(name)
        if idx >= 0:
            self.flux_combo.setCurrentIndex(idx)
        self.select_level(level)

    # --- loading ---------------------------------------------------------
    def _on_loaded(self, payload) -> None:
        name, data, check = payload
        only_check = self._data.get(name) is data
        self._data[name] = data
        self._checks[name] = check
        if name == self.flux_combo.currentText():
            self._update_rail()
            if only_check and self._views:  # keep the plot, also its zoom
                self._fill_settings()
                self._update_buttons()
            else:
                self._show_level()

    def _on_load_failed(self, message: str) -> None:
        self._set_views([], f"Cannot load the saved levels: {message}")

    @property
    def views(self) -> list:
        """The views of the selected level (for tests)."""
        return list(self._views)

    def select_level(self, level: str) -> None:
        """Show ``level`` of the selected flux."""
        self._on_stage_selected(_LEVELS.index(level))

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self.setup.dirty:
            answer = QMessageBox.question(
                self, "Close", "The site file has changes that are not saved. Close anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if self._process is not None:
            answer = QMessageBox.question(
                self, "Close", "A run is still running. Stop it and close?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._process.kill()
            self._process.waitForFinished(5000)
        super().closeEvent(event)


class _MainWindowHost(QObject):
    """Main window for a run viewer started alone, made on first use."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.window = None

    def open_data(self, frame, source: str, site: dict) -> None:
        from diive.gui.app import new_main_window
        # A closed main window has let go of the app-wide managers: make a new one
        if self.window is not None and not self.window.isVisible():
            self.window.deleteLater()
            self.window = None
        if self.window is None:
            self.window = new_main_window()
        self.window.open_run_level(frame, source, site)


def run_viewer(folder=None, compare=None, site_file=None, setup_folder=None) -> int:
    """Start a Qt application with only the run viewer, compared with the
    result folder ``compare`` if given. Without ``folder`` the window shows
    the site setup, with ``site_file`` open, or with ``setup_folder`` as the
    folder for a new site. **Open in the GUI** opens the main window. Returns
    the Qt exit code."""
    from diive.gui import _create_application
    from diive.gui import config, theme
    from diive.gui.widgets.worker import shutdown_process_pool
    app = _create_application()
    app.aboutToQuit.connect(shutdown_process_pool)
    theme.manager.load_dict(config.load_config().get("theme", {}))
    theme.manager.apply()
    window = RunViewer(folder, compare=compare, site_file=site_file,
                       setup_folder=setup_folder)
    screen = window.screen()
    if screen is not None:  # the window fits the work area
        avail = screen.availableGeometry()
        window.resize(min(window.width(), avail.width()), min(window.height(), avail.height()))
    host = _MainWindowHost(window)
    window.openInGui.connect(host.open_data)
    window.show()
    return app.exec()
