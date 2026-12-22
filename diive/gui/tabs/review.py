"""
GUI.TABS.REVIEW: REVIEW QUEUE OF A FLUX CHAIN RESULT
====================================================

Work through the review queue of a result folder of ``diive fluxchain run`` and
write a decision for each item into the decision file of the site.

The tab opens a result folder, loads the saved levels of one flux and lists
the items of the review queue, ranked by the number of records they affect.
For the selected item it shows the affected period and the suggestion of the
queue. **Accept decision** adds a decision (remove the period, or set it to a
value) with a reason to the decision file. **Skip** marks the item as skipped
for this session. The table below lists the decisions in the file, and
**Remove decision** removes one.

The decision file is the file that the site file of the run names (key
``decisions`` of the ``[input]`` table). If the site file names none, the
user picks or makes one, next to the site file by default. **Name in site
file** then writes its name into the site file. The tab never
writes the copy in the result folder. The decisions apply on the next run:
**Re-run from L2** opens the run viewer and starts its re-run. When the run ends,
the tab reads the result folder again.

The library finds the items, gives the series of an item and changes the
decision file (:mod:`diive.flux.postprocessingchain.review`,
:mod:`diive.preprocessing.decisions`). This module only shows what they give.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from diive.gui import theme
from diive.gui.tabs.base import DiiveTab
from diive.gui.widgets.mpl_canvas import MplCanvas
from diive.gui.widgets.tab_chrome import build_titlebar, list_header
from diive.gui.widgets.worker import LatestRunner

_INK = '#455A64'
_RED = '#F44336'
_AMBER = '#FFC107'
_GREEN = '#4CAF50'
_MUTED = '#90A4AE'

#: Item kinds of the review queue, as the list shows them.
KIND_LABELS = {'qcf_rejection': 'QCF rejection', 'long_gap': 'Long gap',
               'budget_spread': 'Budget spread', 'ustar_failed': 'No u* threshold'}

#: Status of an item in the list.
OPEN, DECIDED, SKIPPED = 'open', 'decided', 'skipped'

#: Thresholds of the review queue that the tab shows, with their labels.
_THRESHOLDS = (('qcf_max_rejected', 'QCF rejected share'),
               ('qcf_period_days', 'QCF period (days)'),
               ('gap_min_days', 'Shortest gap (days)'),
               ('budget_max_spread', 'Budget spread'))


def _queue_defaults() -> dict:
    """Default thresholds of ``review_queue``, from its signature."""
    import inspect
    from diive.flux.postprocessingchain.review import review_queue
    params = inspect.signature(review_queue).parameters
    return {name: params[name].default for name, _ in _THRESHOLDS}


def _load_payload(flux, thresholds: dict):
    """Load the saved levels of one flux and find its review items (worker
    thread). Pure."""
    from diive.flux.postprocessingchain.resultview import load_flux
    from diive.flux.postprocessingchain.review import review_queue
    data = load_flux(flux)
    return flux.name, data, review_queue(data, verbose=0, **thresholds)


def _queue_payload(name: str, data, thresholds: dict):
    """Find the review items of loaded levels again (worker thread). Pure."""
    from diive.flux.postprocessingchain.review import review_queue
    return name, data, review_queue(data, verbose=0, **thresholds)


def _site_decision_file(result) -> tuple[Path | None, str | None]:
    """The decision file that the site file of the run names, and a problem
    text if it cannot be found."""
    from diive.flux.postprocessingchain.site import read_site_file
    if not result.site_file or not Path(result.site_file).is_file():
        return None, f"The site file of the run is not found: {result.site_file}"
    try:
        site = read_site_file(result.site_file)
    except (ValueError, KeyError, TypeError, OSError) as err:
        return None, f"The site file cannot be read: {err}"
    if site.decisions is None:
        return None, _NOT_NAMED
    return Path(site.decisions), None


_NOT_NAMED = ("The site file names no decision file. Choose or make one, then click Name in "
              "site file. Else the run does not apply the decisions.")


def _item_key(item) -> tuple:
    return item.kind, item.variable, item.part, item.start, item.end


def _period_text(item) -> str:
    return item.start if item.start == item.end else f"{item.start} to {item.end}"


def _label_qss(color: str) -> str:
    # A widget with its own stylesheet loses the app-wide tooltip style
    return f"QLabel {{ color: {color}; }}" + theme.manager.tooltip_qss()


class ReviewQueueTab(DiiveTab):
    """Review queue of a ``diive fluxchain run`` result, with the decision file
    of the site."""

    title = "Review queue"

    def build(self) -> QWidget:
        self._result = None          # ResultFolder
        self._data = {}              # {flux name: FluxLevelData}
        self._items = []             # ReviewItem of the selected flux, queue order
        self._skipped = set()        # _item_key of the items skipped in this session
        self._decision_file = None   # Path of the decision file
        self._log = None             # DecisionLog of the decision file
        self._viewer = None          # RunViewer of Re-run from L2, made on first use
        self._defaults = _queue_defaults()

        root = QWidget()
        self._runner = LatestRunner(root)
        self._runner.done.connect(self._on_loaded)
        self._runner.failed.connect(self._on_load_failed)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        self.open_btn = QPushButton("Open result folder...")
        self.open_btn.setToolTip("Open a result folder of diive fluxchain run")
        self.open_btn.clicked.connect(self._choose_folder)
        self.flux_combo = QComboBox()
        self.flux_combo.setMinimumWidth(100)
        self.flux_combo.setToolTip("Flux of the result folder")
        self.flux_combo.currentTextChanged.connect(self._on_flux_changed)
        self.reload_btn = QPushButton("Reload")
        self.reload_btn.setToolTip("Read the result folder and the decision file again, "
                                   "for example after a re-run")
        self.reload_btn.clicked.connect(self.reload)
        outer.addLayout(build_titlebar(self.title, QLabel("Flux"), self.flux_combo,
                                       self.reload_btn, self.open_btn))

        body = QWidget()
        bv = QVBoxLayout(body)
        bv.setContentsMargins(10, 0, 10, 8)
        self.info = QLabel("Open a result folder of diive fluxchain run.")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setStyleSheet(_label_qss(_MUTED))
        bv.addWidget(self.info)
        file_row = QHBoxLayout()
        self.file_label = QLabel("Decision file: none")
        self.file_label.setWordWrap(True)
        self.file_label.setTextFormat(Qt.TextFormat.PlainText)
        file_row.addWidget(self.file_label, stretch=1)
        self.file_btn = QPushButton("Choose decision file...")
        self.file_btn.setToolTip("Choose or make the decision file. Default: decisions.toml "
                                 "next to the site file.")
        self.file_btn.clicked.connect(self._choose_decision_file)
        file_row.addWidget(self.file_btn)
        self.name_btn = QPushButton("Name in site file")
        self.name_btn.setToolTip("Write the name of this decision file into the [input] table "
                                 "of the site file (decisions = ...), so that the run applies it")
        self.name_btn.clicked.connect(self.name_in_site_file)
        self.name_btn.setVisible(False)
        file_row.addWidget(self.name_btn)
        bv.addLayout(file_row)
        self.problem = QLabel("")
        self.problem.setWordWrap(True)
        self.problem.setTextFormat(Qt.TextFormat.PlainText)
        self.problem.setStyleSheet(_label_qss(_RED))
        self.problem.setVisible(False)
        bv.addWidget(self.problem)

        # Thresholds of the queue
        th_row = QHBoxLayout()
        self.thresholds = {}
        for name, label in _THRESHOLDS:
            default = self._defaults[name]
            if isinstance(default, int):
                box = QSpinBox()
                box.setRange(1, 366)
            else:
                box = QDoubleSpinBox()
                box.setDecimals(2)
                box.setSingleStep(0.05 if default < 1 else 1.0)
                box.setRange(0.0, 1.0 if name == 'qcf_max_rejected' else 1000.0)
            box.setValue(default)
            box.setToolTip(f"review_queue({name}=...). Default {default}.")
            th_row.addWidget(QLabel(label))
            th_row.addWidget(box)
            self.thresholds[name] = box
        th_row.addStretch(1)
        self.find_btn = QPushButton("Find items")
        self.find_btn.setToolTip("Make the review queue again with these thresholds")
        self.find_btn.clicked.connect(self.find_items)
        th_row.addWidget(self.find_btn)
        bv.addLayout(th_row)

        split = QSplitter()
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        lv.addWidget(list_header("Review items", "most records affected first"))
        self.items_table = QTableWidget(0, 4)
        self.items_table.setHorizontalHeaderLabels(["Status", "Item", "Period", "Records"])
        self.items_table.verticalHeader().setVisible(False)
        self.items_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.items_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.items_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.items_table.horizontalHeader()
        for col in (0, 1, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.items_table.currentCellChanged.connect(self._on_item_changed)
        lv.addWidget(self.items_table, stretch=2)
        self.suggestion = QLabel("")
        self.suggestion.setWordWrap(True)
        self.suggestion.setTextFormat(Qt.TextFormat.PlainText)
        self.suggestion.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lv.addWidget(self.suggestion)

        lv.addWidget(list_header("Decision", "for the selected item"))
        form = QFormLayout()
        self.variable_label = QLabel("")
        form.addRow("Variable", self.variable_label)
        self.action_combo = QComboBox()
        self.action_combo.addItems(["remove", "set_value"])
        self.action_combo.setToolTip("remove: set the records of the period to missing. "
                                     "set_value: set them to the value.")
        self.action_combo.currentTextChanged.connect(self._on_action_changed)
        form.addRow("Action", self.action_combo)
        self.value_edit = QLineEdit()
        self.value_edit.setPlaceholderText("value for set_value")
        self.value_edit.setEnabled(False)
        form.addRow("Value", self.value_edit)
        self.start_edit = QLineEdit()
        self.start_edit.setToolTip("First moment of the period, a date or date and time")
        form.addRow("Start", self.start_edit)
        self.end_edit = QLineEdit()
        self.end_edit.setToolTip("Last moment of the period. A bare date includes the whole day.")
        form.addRow("End", self.end_edit)
        self.reason_edit = QLineEdit()
        self.reason_edit.setPlaceholderText("why, in a few words (required)")
        form.addRow("Reason", self.reason_edit)
        self.author_edit = QLineEdit()
        self.author_edit.setPlaceholderText("initials")
        form.addRow("Author", self.author_edit)
        lv.addLayout(form)
        buttons = QHBoxLayout()
        self.accept_btn = QPushButton("Accept decision")
        self.accept_btn.setToolTip("Add the decision to the decision file")
        self.accept_btn.clicked.connect(self.accept_item)
        buttons.addWidget(self.accept_btn)
        self.skip_btn = QPushButton("Skip")
        self.skip_btn.setToolTip("Keep the item as it is and go to the next open item. "
                                 "Skipped items are not saved.")
        self.skip_btn.clicked.connect(self.skip_item)
        buttons.addWidget(self.skip_btn)
        buttons.addStretch(1)
        lv.addLayout(buttons)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setStyleSheet(_label_qss(_MUTED))
        rv.addWidget(self.status)
        self.canvas = MplCanvas()
        rv.addWidget(self.canvas, stretch=3)
        rv.addWidget(list_header("Decisions in the file", "applied in this order on every run"))
        self.decisions_table = QTableWidget(0, 8)
        self.decisions_table.setHorizontalHeaderLabels(
            ["Variable", "Action", "Start", "End", "Value", "Reason", "Author", "Decided"])
        self.decisions_table.verticalHeader().setVisible(False)
        self.decisions_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.decisions_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.decisions_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.decisions_table.horizontalHeader().setStretchLastSection(True)
        rv.addWidget(self.decisions_table, stretch=1)
        dec_row = QHBoxLayout()
        self.remove_btn = QPushButton("Remove decision")
        self.remove_btn.setToolTip("Remove the selected decision from the decision file")
        self.remove_btn.clicked.connect(self._confirm_remove)
        dec_row.addWidget(self.remove_btn)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setStyleSheet(_label_qss(_INK))
        dec_row.addWidget(self.note, stretch=1)
        self.rerun_btn = QPushButton("Re-run from L2")
        self.rerun_btn.setToolTip("Open the run viewer and run the chain again from L2, so "
                                  "that the run applies the decisions")
        self.rerun_btn.clicked.connect(self.rerun)
        dec_row.addWidget(self.rerun_btn)
        rv.addLayout(dec_row)
        split.addWidget(right)
        split.setSizes([480, 820])
        bv.addWidget(split, stretch=1)
        outer.addWidget(body, stretch=1)
        self._update_buttons()
        return root

    # --- result folder and flux ------------------------------------------
    def open_folder(self, folder) -> bool:
        """Show the review queue of the result folder ``folder``. Returns False
        if it cannot be read."""
        from diive.flux.postprocessingchain.resultview import read_result
        try:
            result = read_result(folder)
        except (ValueError, OSError) as err:
            QMessageBox.warning(self.widget(), "Open result folder", str(err))
            return False
        self._runner.cancel()
        self._result = result
        self._data, self._items, self._skipped = {}, [], set()
        self._say("")
        name = result.site_id or Path(result.folder).name
        site_text = f"site file {result.site_file}" if result.site_file else "site file unknown"
        self.info.setText(f"{name} · {result.folder} · {site_text}")
        path, problem = _site_decision_file(result)
        self._set_decision_file(path, problem)
        self.flux_combo.blockSignals(True)
        self.flux_combo.clear()
        self.flux_combo.addItems(list(result.fluxes))
        self.flux_combo.blockSignals(False)
        self._on_flux_changed(self.flux_combo.currentText())
        return True

    def reload(self) -> None:
        """Read the result folder and the decision file again, with the same flux."""
        if self._result is None:
            return
        name = self.flux_combo.currentText()
        chosen = self._decision_file
        if not self.open_folder(self._result.folder):
            return
        if self._decision_file is None and chosen is not None:
            self._set_decision_file(chosen, None)
        idx = self.flux_combo.findText(name)
        if idx >= 0:
            self.flux_combo.setCurrentIndex(idx)

    def _choose_folder(self) -> None:
        start = str(Path(self._result.folder).parent) if self._result else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self.widget(), "Open result folder", start)
        if folder:
            self.open_folder(folder)

    def _on_flux_changed(self, name: str) -> None:
        if self._result is None or name not in self._result.fluxes:
            return
        self._items = []
        self._fill_items()
        flux = self._result.fluxes[name]
        if not flux.saved:
            self.status.setText(f"Flux {name} has no saved levels.")
            return
        self.status.setText(f"Loading the saved levels of {name}...")
        if name in self._data:
            self._runner.submit(_queue_payload, name, self._data[name], self._threshold_values())
        else:
            self._runner.submit(_load_payload, flux, self._threshold_values())
        self._update_buttons()

    def _threshold_values(self) -> dict:
        return {name: box.value() for name, box in self.thresholds.items()}

    def find_items(self) -> None:
        """Make the review queue of the selected flux again with the thresholds
        of the tab."""
        self._on_flux_changed(self.flux_combo.currentText())

    def _on_loaded(self, payload) -> None:
        name, data, items = payload
        self._data[name] = data
        if name != self.flux_combo.currentText():
            return
        self._items = list(items)
        self._fill_items()
        n = len(self._items)
        self.status.setText(f"{n} review item(s) for {name}." if n else
                            f"No review items for {name} with these thresholds.")
        self._select_next_open(0)
        self._update_buttons()

    def _on_load_failed(self, message: str) -> None:
        self.status.setText(f"Cannot load the saved levels: {message}")
        self._update_buttons()

    # --- decision file ---------------------------------------------------
    def _set_decision_file(self, path: Path | None, problem: str | None) -> None:
        from diive.preprocessing.decisions import DecisionLog
        self._decision_file = Path(path) if path is not None else None
        self._log = None
        unnamed = False
        if self._decision_file is not None:
            try:
                self._log = (DecisionLog.read(self._decision_file)
                             if self._decision_file.is_file() else DecisionLog())
            except (ValueError, OSError) as err:
                problem = f"The decision file cannot be read: {err}"
        if problem is None and self._decision_file is not None and self._result is not None:
            named, site_problem = _site_decision_file(self._result)
            unnamed = (site_problem == _NOT_NAMED or
                       (named is not None and named.resolve() != self._decision_file.resolve()))
            if unnamed:
                problem = ("The site file does not name this decision file. Click Name in site "
                           "file, else the run does not apply these decisions.")
            elif site_problem is not None:
                problem = site_problem
        self.file_label.setText(f"Decision file: {self._decision_file}"
                                if self._decision_file is not None else "Decision file: none")
        self.problem.setText(problem or "")
        self.problem.setVisible(bool(problem))
        self.name_btn.setVisible(unnamed)
        self._fill_decisions()
        self._fill_items()
        self._update_buttons()

    def _choose_decision_file(self) -> None:
        if self._result is None:
            return
        if self._decision_file is not None:
            start = self._decision_file
        elif self._result.site_file:
            from diive.flux.postprocessingchain.sitetemplate import DECISIONS_FILE
            start = Path(self._result.site_file).parent / DECISIONS_FILE
        else:
            start = Path.home() / 'decisions.toml'
        path, _ = QFileDialog.getSaveFileName(
            self.widget(), "Choose or make a decision file", str(start),
            "TOML files (*.toml)",
            options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            self.use_decision_file(path)

    def use_decision_file(self, path) -> bool:
        """Use the decision file ``path``. A missing file is made from the
        template. Returns False if the file cannot be used: a file in the
        result folder (the run writes its copy again) or in the diive package."""
        import diive
        from diive.flux.postprocessingchain.sitetemplate import DECISIONS_TEMPLATE
        path = Path(path).resolve()
        blocked = [Path(diive.__file__).parent.resolve()]
        if self._result is not None:
            blocked.append(Path(self._result.folder).resolve())
        for folder in blocked:
            if path.is_relative_to(folder):
                QMessageBox.warning(self.widget(), "Decision file",
                                    f"Choose a file outside {folder}.")
                return False
        if not path.exists():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(DECISIONS_TEMPLATE, encoding='utf-8')
            except OSError as err:
                QMessageBox.warning(self.widget(), "Decision file", f"Cannot make the file: {err}")
                return False
        self._set_decision_file(path, None)
        return True

    def name_in_site_file(self) -> bool:
        """Write the name of the decision file into the ``[input]`` table of the
        site file of the run. Returns False if nothing was written (the status
        says why)."""
        from diive.flux.postprocessingchain.site import set_decision_file
        if self._result is None or self._decision_file is None or not self._result.site_file:
            return False
        try:
            value = set_decision_file(self._result.site_file, self._decision_file)
        except (ValueError, OSError) as err:
            self._say(str(err), error=True)
            return False
        self._set_decision_file(self._decision_file, None)
        self._say(f"The site file now names the decision file (decisions = \"{value}\"). "
                  f"The decisions apply on the next run.")
        return True

    def _fill_decisions(self) -> None:
        decisions = self._log.decisions if self._log is not None else ()
        table = self.decisions_table
        table.setRowCount(len(decisions))
        for row, d in enumerate(decisions):
            values = [d.variable, d.action, d.start, d.end,
                      '' if d.value is None else f"{d.value:g}", d.reason, d.author, d.decided]
            for col, text in enumerate(values):
                cell = QTableWidgetItem(str(text))
                cell.setToolTip(d.reason)
                table.setItem(row, col, cell)
        table.resizeColumnsToContents()

    # --- items -----------------------------------------------------------
    def item_status(self, item) -> str:
        """``'decided'`` if a decision in the file covers the item, ``'skipped'``
        if it was skipped in this session, else ``'open'``."""
        from diive.flux.postprocessingchain.review import covering_decisions
        if self._log is not None and covering_decisions(item, self._log):
            return DECIDED
        return SKIPPED if _item_key(item) in self._skipped else OPEN

    def _fill_items(self) -> None:
        table = self.items_table
        current = table.currentRow()
        table.blockSignals(True)
        table.setRowCount(len(self._items))
        colors = {OPEN: _INK, DECIDED: _GREEN, SKIPPED: _MUTED}
        for row, item in enumerate(self._items):
            status = self.item_status(item)
            label = KIND_LABELS.get(item.kind, item.kind)
            if item.part:
                label += f" ({item.part})"
            texts = [status, label, _period_text(item), f"{item.rank:,}"]
            for col, text in enumerate(texts):
                cell = QTableWidgetItem(text)
                cell.setToolTip(item.suggestion)
                cell.setForeground(QBrush(QColor(colors[status])))
                if col == 3:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, col, cell)
        table.blockSignals(False)
        if 0 <= current < len(self._items):
            table.setCurrentCell(current, 0)

    @property
    def items(self) -> list:
        """The review items of the selected flux, in queue order (for tests)."""
        return list(self._items)

    def _current_item(self):
        row = self.items_table.currentRow()
        return self._items[row] if 0 <= row < len(self._items) else None

    def _select_next_open(self, start: int) -> None:
        """Select the first open item from row ``start`` on, else the first
        open item, else keep the selection."""
        rows = list(range(start, len(self._items))) + list(range(0, start))
        row = next((r for r in rows if self.item_status(self._items[r]) == OPEN), None)
        if row is None:
            row = start if start < len(self._items) else (0 if self._items else None)
        if row is not None:
            self.items_table.setCurrentCell(row, 0)
        self._show_item()

    def _on_item_changed(self, row: int, _col: int, prev_row: int, _prev_col: int) -> None:
        if row != prev_row:
            self._show_item()

    def _show_item(self) -> None:
        item = self._current_item()
        self._update_buttons()
        if item is None:
            self.suggestion.setText("")
            self.variable_label.setText("")
            for edit in (self.start_edit, self.end_edit):
                edit.clear()
            self.canvas.fig.clear()
            self.canvas.draw()
            return
        self.suggestion.setText(f"{item.suggestion}\n{item.measure_name}: {item.measure:,.3g}")
        self.variable_label.setText(item.decision_variable)
        self.start_edit.setText(item.start)
        self.end_edit.setText(item.end)
        self._draw_item(item)

    def _draw_item(self, item) -> None:
        import pandas as pd
        from diive.flux.postprocessingchain.review import item_view
        from diive.gui.runviewer import draw_view
        data = self._data.get(self.flux_combo.currentText())
        fig = self.canvas.fig
        try:
            view = item_view(data, item) if data is not None else None
            if view is None or not len(view.values):
                fig.clear()
                ax = fig.add_subplot()
                ax.text(0.5, 0.5, "No series for this item", ha='center', va='center')
                ax.set_axis_off()
            else:
                draw_view(fig, view)
                lo, hi = pd.Timestamp(item.start), pd.Timestamp(item.end)
                if len(item.end) == 10:
                    hi = hi + pd.Timedelta(days=1)
                fig.axes[0].axvspan(lo, hi, color=_AMBER, alpha=0.18, lw=0, zorder=0)
        except Exception as err:  # show the error instead of a stale figure
            fig.clear()
            ax = fig.add_subplot()
            ax.text(0.5, 0.5, f"Cannot plot:\n{err}", ha='center', va='center')
            ax.set_axis_off()
        self.canvas.draw()

    def _on_action_changed(self, action: str) -> None:
        self.value_edit.setEnabled(action == 'set_value')

    def _update_buttons(self) -> None:
        has_item = self._current_item() is not None
        has_file = self._decision_file is not None and self._log is not None
        self.accept_btn.setEnabled(has_item and has_file)
        self.accept_btn.setToolTip("Add the decision to the decision file" if has_file else
                                   "Choose a decision file first")
        self.skip_btn.setEnabled(has_item)
        self.remove_btn.setEnabled(has_file and bool(self._log and self._log.decisions))
        self.file_btn.setEnabled(self._result is not None)
        self.reload_btn.setEnabled(self._result is not None)
        self.find_btn.setEnabled(self._result is not None)
        self.rerun_btn.setEnabled(self._result is not None and bool(self._result.site_file))

    # --- decisions -------------------------------------------------------
    def accept_item(self) -> bool:
        """Add the decision of the form for the selected item to the decision
        file. Returns False if nothing was written (the status says why)."""
        from diive.preprocessing.decisions import add_decision
        item = self._current_item()
        if item is None or self._decision_file is None:
            return False
        action = self.action_combo.currentText()
        value = None
        if action == 'set_value':
            try:
                value = float(self.value_edit.text())
            except ValueError:
                self._say("Type a number as the value.", error=True)
                return False
        args = item.decision_args(reason=self.reason_edit.text().strip(),
                                  author=self.author_edit.text().strip(), action=action,
                                  value=value, start=self.start_edit.text().strip(),
                                  end=self.end_edit.text().strip())
        try:
            self._log = add_decision(self._decision_file, **args)
        except (ValueError, OSError) as err:
            self._say(str(err), error=True)
            return False
        self.reason_edit.clear()
        self.value_edit.clear()
        self._after_change(f"Decision added to {self._decision_file.name}.")
        self._select_next_open(self.items_table.currentRow())
        return True

    def skip_item(self) -> None:
        """Mark the selected item as skipped and select the next open item."""
        item = self._current_item()
        if item is None:
            return
        self._skipped.add(_item_key(item))
        row = self.items_table.currentRow()
        self._fill_items()
        self._select_next_open(row)

    def _confirm_remove(self) -> None:
        row = self.decisions_table.currentRow()
        if self._log is None or not 0 <= row < len(self._log.decisions):
            self._say("Select a decision in the table.", error=True)
            return
        d = self._log.decisions[row]
        answer = QMessageBox.question(
            self.widget(), "Remove decision",
            f"Remove the decision on {d.variable} ({d.action}, {d.start} to {d.end}) "
            f"from {self._decision_file.name}?")
        if answer == QMessageBox.StandardButton.Yes:
            self.remove_decision(row)

    def remove_decision(self, index: int) -> bool:
        """Remove the decision at position ``index`` from the decision file.
        Returns False if nothing was removed (the status says why)."""
        from diive.preprocessing.decisions import remove_decision
        if self._decision_file is None:
            return False
        try:
            self._log = remove_decision(self._decision_file, index)
        except (ValueError, IndexError, OSError) as err:
            self._say(str(err), error=True)
            return False
        self._after_change(f"Decision removed from {self._decision_file.name}.")
        return True

    def _after_change(self, text: str) -> None:
        self._fill_decisions()
        self._fill_items()
        self._update_buttons()
        self._say(f"{text} The decisions apply on the next run. Click Re-run from L2 to "
                  f"run the chain again.")

    def _say(self, text: str, error: bool = False) -> None:
        self.note.setStyleSheet(_label_qss(_RED if error else _INK))
        self.note.setText(text)

    # --- re-run ----------------------------------------------------------
    def rerun(self) -> bool:
        """Open the run viewer on the result folder and start its re-run from
        L2. Returns False if the run did not start (the run viewer then shows
        why on its Re-run button)."""
        from diive.gui.runviewer import RunViewer
        if self._result is None:
            return False
        if self._viewer is None:
            self._viewer = RunViewer()
            # The main window opens the data of Open in the GUI, if there is one
            handler = getattr(self.widget().window(), 'open_run_level', None)
            if handler is not None:
                self._viewer.openInGui.connect(handler)
            self._viewer.runFinished.connect(self._on_run_finished)
        if not self._viewer.open_folder(self._result.folder):
            return False
        self._viewer.select_level('L2')
        self._viewer.show()
        self._viewer.raise_()
        started = self._viewer.rerun()
        self._say("The run viewer runs the chain from L2. The tab reads the result folder "
                  "again when the run is done." if started else
                  "The run viewer cannot run the chain now. Its Re-run button says why.",
                  error=not started)
        return started

    def _on_run_finished(self, ok: bool) -> None:
        """Read the result folder again after a re-run of the run viewer."""
        if not ok:
            self._say("The run failed. See the output in the run viewer.", error=True)
            return
        self.reload()
        self._say("The run is done. The list shows the review items of the new results.")

    # --- project state ---------------------------------------------------
    def save_state(self) -> dict:
        state = {'author': self.author_edit.text()}
        if self._result is not None:
            state['folder'] = str(self._result.folder)
        return state

    def restore_state(self, state: dict) -> None:
        self.author_edit.setText(str(state.get('author', '')))
        folder = state.get('folder')
        if folder and Path(folder).is_dir():
            self.open_folder(folder)
