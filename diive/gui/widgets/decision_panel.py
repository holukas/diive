"""
GUI.WIDGETS.DECISION_PANEL: MANUAL DECISIONS
============================================

Widgets to write manual decisions into the decision file of a site: the fields
of a decision, the table of the decisions in a file, and the panel of the run
viewer that takes the period from a plot.

The library reads and writes the decision file
(:mod:`diive.preprocessing.decisions`). These widgets only collect what the user
gives and show what is in the file.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from diive.gui import config, theme

_INK, _RED, _AMBER, _MUTED = '#455A64', '#F44336', '#FFC107', '#90A4AE'
_BLUE = '#2196F3'

#: Decisions of one variable that the plot shades at most.
_MAX_SHADED = 300


def label_qss(color: str) -> str:
    """Text colour of a label. A widget with its own stylesheet loses the
    app-wide tooltip style, so it is added again."""
    return f"QLabel {{ color: {color}; }}" + theme.manager.tooltip_qss()


class DecisionFields(QWidget):
    """The fields of one decision: action, value, period, reason and author.

    Args:
        variable: Widget for the variable, shown first.
        compact: Two rows instead of one row per field.
    """

    def __init__(self, variable: QWidget, compact: bool = False,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.action_combo = QComboBox()
        self.action_combo.addItems(["remove", "set_value"])
        self.action_combo.setToolTip("remove: set the records of the period to missing. "
                                     "set_value: set them to the value.")
        self.action_combo.currentTextChanged.connect(self._on_action_changed)
        self.value_edit = QLineEdit()
        self.value_edit.setPlaceholderText("value for set_value")
        self.value_edit.setEnabled(False)
        self.start_edit = QLineEdit()
        self.start_edit.setToolTip("First moment of the period, a date (2024-07-03) or a date "
                                   "and time (2024-07-03 14:30)")
        self.end_edit = QLineEdit()
        self.end_edit.setToolTip("Last moment of the period. A date without a time includes "
                                 "the whole day.")
        self.reason_edit = QLineEdit()
        self.reason_edit.setPlaceholderText("why, in a few words (required)")
        self.author_edit = QLineEdit()
        self.author_edit.setPlaceholderText("initials")
        fields = [("Variable", variable), ("Action", self.action_combo),
                  ("Value", self.value_edit), ("Start", self.start_edit),
                  ("End", self.end_edit), ("Reason", self.reason_edit),
                  ("Author", self.author_edit)]
        if not compact:
            form = QFormLayout(self)
            form.setContentsMargins(0, 0, 0, 0)
            for label, widget in fields:
                form.addRow(label, widget)
            return
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        for part in (fields[:5], fields[5:]):
            row = QHBoxLayout()
            for label, widget in part:
                row.addWidget(QLabel(label))
                row.addWidget(widget, stretch=4 if label == "Reason" else 1)
            outer.addLayout(row)

    def _on_action_changed(self, action: str) -> None:
        self.value_edit.setEnabled(action == 'set_value')

    def set_period(self, start: str, end: str) -> None:
        self.start_edit.setText(start)
        self.end_edit.setText(end)

    def values(self) -> dict:
        """The fields as arguments of ``add_decision``, without the variable.

        Raises:
            ValueError: The value for ``set_value`` is not a number.
        """
        action, value = self.action_combo.currentText(), None
        if action == 'set_value':
            try:
                value = float(self.value_edit.text())
            except ValueError:
                raise ValueError("Type a number as the value.") from None
        return {'action': action, 'value': value, 'start': self.start_edit.text().strip(),
                'end': self.end_edit.text().strip(), 'reason': self.reason_edit.text().strip(),
                'author': self.author_edit.text().strip()}

    def clear_entry(self) -> None:
        """Clear the reason and the value after a decision was saved."""
        self.reason_edit.clear()
        self.value_edit.clear()


class DecisionTable(QTableWidget):
    """The decisions of a decision file, one row per decision in file order."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, 8, parent)
        self.setHorizontalHeaderLabels(
            ["Variable", "Action", "Start", "End", "Value", "Reason", "Author", "Decided"])
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.horizontalHeader().setStretchLastSection(True)

    def show_log(self, log) -> None:
        """Show the decisions of ``log`` (``DecisionLog`` or None)."""
        decisions = log.decisions if log is not None else ()
        self.setRowCount(len(decisions))
        for row, d in enumerate(decisions):
            values = [d.variable, d.action, d.start, d.end,
                      '' if d.value is None else f"{d.value:g}", d.reason, d.author, d.decided]
            for col, text in enumerate(values):
                cell = QTableWidgetItem(str(text))
                cell.setToolTip(d.reason)
                self.setItem(row, col, cell)
        self.resizeColumnsToContents()


def confirm_remove(parent: QWidget, decision, file_name: str) -> bool:
    """Ask before a decision goes out of the file."""
    d = decision
    answer = QMessageBox.question(
        parent, "Remove decision", f"Remove the decision on {d.variable} ({d.action}, "
                                   f"{d.start} to {d.end}) from {file_name}?")
    return answer == QMessageBox.StandardButton.Yes


class DecisionPanel(QWidget):
    """Panel of the run viewer for manual decisions.

    The user selects a period in the time series plot, gives a reason and saves
    the decision into the decision file of the site. If the site file names no
    decision file, the panel makes ``decisions.toml`` next to it, after a
    question.

    ``changed`` is emitted after the file changed, ``runRequested`` when the user
    wants to run the chain again, and ``variableChanged`` when another variable
    is selected.
    """

    changed = Signal()
    runRequested = Signal()  # noqa: N815 (Qt signal name)
    variableChanged = Signal(str)  # noqa: N815 (Qt signal name)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._site_file = None   # Path of the site file of the result
        self._path = None        # Path of the decision file
        self._log = None         # DecisionLog
        self._data = None        # FluxLevelData of the selected flux
        self._flux = ''
        self._selector = None    # SpanSelector on the plot
        self._ax = None
        self._selected = None    # patch of the selected period
        self._shaded = []        # patches of the saved decisions
        self._error = ''         # why no decision can be saved

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 4, 0, 0)
        self.file_label = QLabel("")
        self.file_label.setTextFormat(Qt.TextFormat.PlainText)
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet(label_qss(_MUTED))
        outer.addWidget(self.file_label)
        self.variable_combo = QComboBox()
        self.variable_combo.setMinimumWidth(150)
        self.variable_combo.setToolTip("The flux, or a driver of the chain. The plot shows the "
                                       "selected driver.")
        self.variable_combo.currentIndexChanged.connect(self._on_variable_changed)
        self.fields = DecisionFields(self.variable_combo, compact=True)
        self.fields.author_edit.setText(str(config.load_config().get('decision_author', '')))
        self.fields.start_edit.editingFinished.connect(self._on_period_typed)
        self.fields.end_edit.editingFinished.connect(self._on_period_typed)
        outer.addWidget(self.fields)
        row = QHBoxLayout()
        self.save_btn = QPushButton("Save decision")
        self.save_btn.setToolTip("Add the decision to the decision file of the site")
        self.save_btn.clicked.connect(self.save)
        row.addWidget(self.save_btn)
        self.remove_btn = QPushButton("Remove decision")
        self.remove_btn.setToolTip("Remove the selected decision of the table from the file")
        self.remove_btn.clicked.connect(self._confirm_remove)
        row.addWidget(self.remove_btn)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        row.addWidget(self.note, stretch=1)
        self.run_btn = QPushButton("Run again")
        self.run_btn.clicked.connect(self._on_run_clicked)
        row.addWidget(self.run_btn)
        outer.addLayout(row)
        self.table = DecisionTable()
        self.table.setMaximumHeight(92)
        outer.addWidget(self.table)

    # --- context ---------------------------------------------------------
    def set_flux(self, site_file, flux: str, data) -> None:
        """Show the decisions of the site file ``site_file`` for ``flux``. ``data``
        are the loaded levels of the flux, None while they load."""
        from diive.flux.postprocessingchain.resultview import decision_columns
        columns = decision_columns(data) if data is not None else {}
        self._site_file = Path(site_file) if site_file else None
        same = flux == self._flux and list(columns) == self.variables()
        self._flux, self._data = flux, data
        if not same:
            self.variable_combo.blockSignals(True)
            self.variable_combo.clear()
            for name, text in columns.items():
                self.variable_combo.addItem(name if text == name else f"{name} ({text})", name)
            self.variable_combo.blockSignals(False)
            self.fields.set_period('', '')
            self._update_action()
        self.reload()

    def variables(self) -> list[str]:
        return [self.variable_combo.itemData(i) for i in range(self.variable_combo.count())]

    @property
    def variable(self) -> str:
        """The selected column."""
        return self.variable_combo.currentData() or ''

    @property
    def is_driver(self) -> bool:
        """True if the selected variable is not the flux."""
        return bool(self.variable) and self.variable != self._flux

    def show_flux(self) -> None:
        """Select the flux again."""
        if self.is_driver:
            self.variable_combo.setCurrentIndex(self.variables().index(self._flux))

    def reload(self) -> None:
        """Read the decision file of the site again."""
        from diive.flux.postprocessingchain.site import read_site_file
        from diive.preprocessing.decisions import DecisionLog
        self._path, self._log, self._error = None, None, ''
        text = "The site file names no decision file yet."
        if self._site_file is None or not self._site_file.is_file():
            self._error = text = f"The site file of the run is not found: {self._site_file}"
        else:
            try:
                self._path = read_site_file(self._site_file).decisions
                if self._path is not None:
                    self._log = DecisionLog.read(self._path)
                    text = f"Decision file: {self._path}"
            except (ValueError, KeyError, TypeError, OSError) as err:
                self._error = text = str(err)
        self.file_label.setText(text)
        self.file_label.setStyleSheet(label_qss(_RED if self._error else _MUTED))
        self.table.show_log(self._log)
        self.table.setVisible(bool(self._log and self._log.decisions))
        self._update_buttons()

    def set_run_block(self, reason: str | None) -> None:
        """Why the chain cannot run now, None if it can."""
        self.run_btn.setEnabled(reason is None)
        self.run_btn.setToolTip(reason or "Run the levels that changed again, for all fluxes "
                                          "(diive fluxchain run)")

    def _update_buttons(self) -> None:
        self.save_btn.setEnabled(not self._error and self._data is not None)
        self.remove_btn.setEnabled(bool(self._log and self._log.decisions))

    def _update_action(self) -> None:
        # The flux only takes removals: they run as a test of Level 3.2
        self.fields.action_combo.setEnabled(self.is_driver)
        if not self.is_driver:
            self.fields.action_combo.setCurrentText('remove')

    def _on_variable_changed(self, _idx: int) -> None:
        self._update_action()
        self.variableChanged.emit(self.variable)

    def _on_run_clicked(self) -> None:
        self.runRequested.emit()

    # --- period ----------------------------------------------------------
    def attach(self, ax) -> None:
        """Use ``ax``, a time series plot, to select a period, and shade the
        periods of the saved decisions on the variable. None: no plot."""
        from matplotlib.widgets import SpanSelector
        self.detach()
        self._ax = ax
        if ax is None:
            return
        xlim = ax.get_xlim()
        for d in (self._log.for_variable(self.variable) if self._log else ())[-_MAX_SHADED:]:
            self._shaded.append(self._shade(d.start, d.end, _AMBER))
        self._show_selected()
        ax.set_xlim(xlim)
        self._selector = SpanSelector(ax, self._on_span, 'horizontal', useblit=True,
                                      props={'facecolor': _BLUE, 'alpha': 0.25})

    def detach(self) -> None:
        if self._selector is not None:
            self._selector.set_visible(False)
            self._selector.disconnect_events()
        for patch in (*self._shaded, self._selected):
            if patch is not None and patch.axes is not None and patch in patch.axes.patches:
                patch.remove()
        self._shaded = []
        self._selector = self._selected = self._ax = None

    def refresh_plot(self) -> None:
        """Shade the decisions again after a change, and keep the zoom."""
        ax = self._ax
        if ax is not None:
            self.attach(ax)
            ax.figure.canvas.draw_idle()

    def _shade(self, start: str, end: str, color: str):
        from diive.preprocessing.decisions import period_bounds
        lo, hi = period_bounds(start, end)
        return self._ax.axvspan(lo, hi, color=color, alpha=0.25, lw=0, zorder=0)

    def _show_selected(self) -> bool:
        """Mark the period of the fields in the plot. False if it is not valid."""
        if self._selected is not None:
            self._selected.remove()
            self._selected = None
        start, end = (e.text().strip() for e in (self.fields.start_edit, self.fields.end_edit))
        if self._ax is None or not (start and end):
            return False
        try:
            self._selected = self._shade(start, end, _BLUE)
        except ValueError:
            return False
        return True

    def _on_span(self, lo: float, hi: float) -> None:
        if hi <= lo or self._data is None:
            return
        import matplotlib.dates as mdates
        from diive.preprocessing.decisions import selected_period
        times = [mdates.num2date(x).replace(tzinfo=None) for x in (lo, hi)]
        self.select_period(*selected_period(self._data.full_df.index, *times))

    def select_period(self, start: str, end: str) -> None:
        """Set the period of the decision and mark it in the plot."""
        self.fields.set_period(start, end)
        self._on_period_typed()

    def _on_period_typed(self) -> None:
        xlim = self._ax.get_xlim() if self._ax is not None else None
        self._show_selected()
        if self._ax is not None:
            self._ax.set_xlim(xlim)
            self._ax.figure.canvas.draw_idle()
        self._say_records()

    def _say_records(self) -> None:
        """Number of records with a value in the period, before the chain."""
        from diive.preprocessing.decisions import Decision
        f = self.fields
        if self._data is None or not (f.start_edit.text().strip() and f.end_edit.text().strip()):
            return
        try:
            d = Decision(variable=self.variable, action='remove', reason='count',
                         start=f.start_edit.text().strip(), end=f.end_edit.text().strip())
        except ValueError as err:
            self.say(str(err), error=True)
            return
        values = self._data.full_df[self.variable]
        n = int(values[d.mask(values.index)].notna().sum())
        self.say(f"The period has {n:,} record(s) of {self.variable} with a value in the input.")

    # --- file ------------------------------------------------------------
    def save(self) -> bool:
        """Add the decision of the fields to the decision file. Returns False if
        nothing was written (the note says why)."""
        from diive.flux.postprocessingchain.site import ensure_decision_file
        from diive.preprocessing.decisions import Decision, add_decision
        if self._error or self._data is None:
            return False
        try:
            values = {'variable': self.variable, **self.fields.values()}
            if not (values['start'] and values['end']):
                raise ValueError("Select a period in the plot, or type the start and the end.")
            Decision(**values)  # before a question about the file
            if self._path is None:
                if not self._confirm_new_file():
                    return False
                self._path = ensure_decision_file(self._site_file)
            add_decision(self._path, **values)
        except (ValueError, OSError) as err:
            self.say(str(err), error=True)
            return False
        saved = config.load_config()
        if saved.get('decision_author', '') != values['author']:
            config.save_config({**saved, 'decision_author': values['author']})
        self.fields.clear_entry()
        self.fields.set_period('', '')
        self._after_change(f"Saved in {self._path.name}. Click Run again to use the decision.")
        return True

    def _confirm_new_file(self) -> bool:
        from diive.flux.postprocessingchain.sitetemplate import DECISIONS_FILE
        path = self._site_file.parent / DECISIONS_FILE
        text = "Use" if path.is_file() else "Make"
        answer = QMessageBox.question(
            self, "Decision file", f"The site file names no decision file. {text} {path} and name "
                                   f"it in the site file?")
        return answer == QMessageBox.StandardButton.Yes

    def _confirm_remove(self) -> None:
        row = self.table.currentRow()
        if self._log is None or not 0 <= row < len(self._log.decisions):
            self.say("Select a decision in the table.", error=True)
        elif confirm_remove(self, self._log.decisions[row], self._path.name):
            self.remove(row)

    def remove(self, index: int) -> bool:
        """Remove the decision at position ``index`` from the decision file."""
        from diive.preprocessing.decisions import remove_decision
        try:
            remove_decision(self._path, index)
        except (ValueError, IndexError, OSError) as err:
            self.say(str(err), error=True)
            return False
        self._after_change(f"Removed from {self._path.name}. Click Run again to use the change.")
        return True

    def _after_change(self, text: str) -> None:
        self.reload()
        self.refresh_plot()
        self.say(text)
        self.changed.emit()

    def say(self, text: str, error: bool = False) -> None:
        self.note.setStyleSheet(label_qss(_RED if error else _INK))
        self.note.setText(text)
