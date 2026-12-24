"""
GUI.SITESETUP: SITE SETUP PAGE OF THE RUN VIEWER
================================================

The page of the run viewer (``diive fluxchain view``) that sets up a site
before the first run: make a new site from the input files or from the template, fill in the site,
the input files, the roles and the fluxes, check the site file, save it and
run it.

The page edits the text of the site file in memory. Each change writes only
its own key into the text, so the comments and the order of the other lines
stay. **Save** writes the text to the file. **Check** checks the text as
``diive fluxchain check`` does, also before it is saved, and shows each
problem next to its value. **Run** saves the file and asks the run viewer to
run it (signal ``runRequested``). The run viewer then shows the run and its
result folder.

The library does the work (:mod:`diive.flux.postprocessingchain.siteedit`,
:func:`~diive.flux.postprocessingchain.sitetemplate.write_site_template` and
:func:`~diive.flux.postprocessingchain.sitetemplate.write_site_from_data`).
This module only shows what it gives.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from diive.gui import theme
from diive.gui.widgets.worker import LatestRunner

_RED = '#F44336'
_GREEN = '#2E9E5B'
_MUTED = '#90A4AE'
_INK = '#455A64'
_SET_BG = '#E3F2FD'     # value set in the site file
_LEVEL_BG = '#ECEFF1'   # level header row
_PROBLEM_BG = '#FFEBEE'

#: Titles of the levels, as in the rail of the run viewer.
_LEVEL_TITLES = {'L2': 'Quality flags', 'L3.1': 'Storage', 'L3.2': 'Outliers',
                 'L3.3': 'u* filter', 'L4.1': 'Gap-filling', 'L4.2': 'Partitioning'}

_ROLE_TITLES = {'ustar': 'u*', 'ta': 'Air temperature', 'ta_f': 'Air temperature, gap-filled',
                'sw_in': 'Shortwave radiation in', 'sw_in_f': 'Shortwave radiation in, gap-filled',
                'vpd': 'VPD', 'vpd_f': 'VPD, gap-filled'}

#: Text of the column box for a role that the site file removes (``ta_f = false``).
NO_COLUMN = '(none)'

_SITE_FIELDS = (('id', 'Site ID', 'for example CH-LAE'),
                ('lat', 'Latitude', 'decimal degrees, -90 to 90, north is positive'),
                ('lon', 'Longitude', 'decimal degrees, -180 to 180, east is positive'),
                ('utc_offset', 'UTC offset', 'whole hours, -12 to 12, the same for all data'))

#: Keys of an ``[[input.source]]`` table that the page shows, with their titles.
_SOURCE_COLUMNS = (('files', 'Files'), ('timestamp_is', 'Timestamp is'), ('columns', 'Columns'))

_UNTIL = ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2')


def _read_input_payload(path: str, files: list, filetype: str, derived: dict, source: list):
    """Read the input files (worker thread). Pure."""
    from diive.flux.postprocessingchain.siteedit import read_input
    return path, read_input(path, files, filetype, derived, source)


def _new_site_payload(folder: str, site_id: str | None, data: list):
    """Write the files of a new site, filled in from the input files (worker thread). Pure."""
    from diive.flux.postprocessingchain.sitetemplate import write_site_from_data
    return write_site_from_data(folder, data, site_id=site_id)


def _check_payload(path: str, text: str, until: str | None):
    """Check the site file text (worker thread). Pure."""
    from diive.flux.postprocessingchain.siteedit import check_setup
    return path, text, check_setup(path, text, until=until)


def _setting_text(value) -> str:
    from diive.flux.postprocessingchain.site import format_setting
    try:
        return format_setting(value)
    except (TypeError, ValueError):
        return str(value)


def _card(title: str, hint: str = '') -> tuple[QFrame, QVBoxLayout]:
    """A white card with a title, as one section of the page."""
    frame = QFrame()
    frame.setObjectName('setupcard')
    border = theme.manager.tokens.get('BORDER', '#E6E6E3')
    frame.setStyleSheet(f"QFrame#setupcard {{ background: white; border: 1px solid {border};"
                        f" border-radius: 10px; }}" + theme.manager.tooltip_qss())
    box = QVBoxLayout(frame)
    box.setContentsMargins(14, 10, 14, 12)
    box.setSpacing(6)
    head = QLabel(f"<b>{theme.manager.label_text(title)}</b>"
                  + (f" <span style='color:{_MUTED}'>{hint}</span>" if hint else ''))
    head.setFont(theme.manager.tracked_font(point_delta=1.0))
    head.setWordWrap(True)
    box.addWidget(head)
    return frame, box


def _error_label() -> QLabel:
    label = QLabel('')
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setStyleSheet(f"QLabel {{ color: {_RED}; }}" + theme.manager.tooltip_qss())
    label.setVisible(False)
    return label


def _field_text(text: str) -> str:
    """A problem text without its ``[table] key = value:`` start, for the
    label under the value. The value is in the field next to it."""
    short = re.sub(r'^\[[\w.-]+\]\s*(\w+\s*(=\s*[^:]*)?)?:\s*', '', text)
    return short[:1].upper() + short[1:] if short else text


def _muted_label(text: str = '') -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"QLabel {{ color: {_MUTED}; }}" + theme.manager.tooltip_qss())
    return label


class SiteSetup(QWidget):
    """Page that sets up a site file: site, input, roles and fluxes.

    ``runRequested(site_file, until)`` asks the run viewer to run the saved
    site file (``until`` is ``''`` for all levels). ``showResults`` asks it to
    show its result page.
    """

    runRequested = Signal(str, str)  # noqa: N815 (Qt signal name)
    showResults = Signal()  # noqa: N815 (Qt signal name)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path = None        # Path of the site file
        self._folder = None      # folder for a new site
        self._text = ''          # site file text with the changes
        self._saved = ''         # site file text as saved
        self._preview = None     # InputPreview of the input files
        self._input_note = ''    # why the input could not be read
        self._check = None       # SetupCheck of the text in _checked
        self._checked = None     # text that _check is for
        self._filling = False
        self._running = False
        self._flux_fields = []   # field name per row of the settings table, None for a level row
        self._runner = LatestRunner(self)        # check
        self._runner.done.connect(self._on_checked)
        self._runner.failed.connect(self._on_check_failed)
        self._input_runner = LatestRunner(self)  # read the input files
        self._input_runner.done.connect(self._on_input_read)
        self._input_runner.failed.connect(self._on_input_failed)
        self._new_runner = LatestRunner(self)    # make a new site from the input files
        self._new_runner.done.connect(self._on_site_made)
        self._new_runner.failed.connect(self._on_new_failed)
        self._errors = {}        # {key: QLabel} for the check problems
        self._editors = {}       # {key: widget} with a red border on a problem

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(8)

        top = QHBoxLayout()
        self.title = QLabel("Site setup")
        self.title.setStyleSheet("font-weight: bold; font-size: 15px;")
        top.addWidget(self.title)
        self.path_label = _muted_label("")
        self.path_label.setWordWrap(False)
        top.addWidget(self.path_label, stretch=1)
        self.new_btn = QPushButton("New site...")
        self.new_btn.setToolTip("Write the files for a new site into a folder: the site file, "
                                "decisions.toml and README.md. Select the input files to fill in "
                                "the site file from them (as diive fluxchain setup --data).")
        self.new_btn.clicked.connect(self._choose_new)
        top.addWidget(self.new_btn)
        open_btn = QPushButton("Open site file...")
        open_btn.clicked.connect(self._choose_open)
        top.addWidget(open_btn)
        self.results_btn = QPushButton("Show results")
        self.results_btn.setToolTip("Show the result folder in the run viewer")
        self.results_btn.clicked.connect(self.showResults)
        self.results_btn.setVisible(False)
        top.addWidget(self.results_btn)
        outer.addLayout(top)

        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setTextFormat(Qt.TextFormat.PlainText)
        outer.addWidget(self.banner)
        self.setup_note = _muted_label("")  # what the input files of a new site do not have
        self.setup_note.setTextFormat(Qt.TextFormat.PlainText)
        self.setup_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setup_note.setVisible(False)
        outer.addWidget(self.setup_note)
        self._errors[''] = _error_label()  # problems of the whole file
        outer.addWidget(self._errors[''])

        self.body = QSplitter()
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        lv.setSpacing(10)
        lv.addWidget(self._site_card())
        lv.addWidget(self._input_card())
        lv.addWidget(self._roles_card())
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(left)
        self.body.addWidget(scroll)
        self.body.addWidget(self._flux_card())
        self.body.setSizes([560, 840])
        outer.addWidget(self.body, stretch=1)

        bottom = QHBoxLayout()
        self.check_btn = QPushButton("Check")
        self.check_btn.setToolTip("Check the site file and its input as diive fluxchain check "
                                  "does. The changes need not be saved.")
        self.check_btn.clicked.connect(self.check)
        bottom.addWidget(self.check_btn)
        self.details_btn = QPushButton("Check output...")
        self.details_btn.setToolTip("Show the full text of the last check")
        self.details_btn.clicked.connect(self._show_check_text)
        bottom.addWidget(self.details_btn)
        self.save_btn = QPushButton("Save")
        self.save_btn.setToolTip("Write the changes into the site file. Comments and the order "
                                 "of the other lines stay.")
        self.save_btn.clicked.connect(self.save)
        bottom.addWidget(self.save_btn)
        self.dirty_label = _muted_label("")
        bottom.addWidget(self.dirty_label)
        bottom.addStretch(1)
        bottom.addWidget(QLabel("Run until"))
        self.until_combo = QComboBox()
        self.until_combo.addItem("all levels", "")
        for level in _UNTIL:
            self.until_combo.addItem(f"{level} {_LEVEL_TITLES[level]}", level)
        self.until_combo.setToolTip("Last level of the run, and of the check")
        bottom.addWidget(self.until_combo)
        self.run_btn = QPushButton("Save and run")
        theme.set_button_role(self.run_btn, "confirm")
        self.run_btn.clicked.connect(self.run)
        bottom.addWidget(self.run_btn)
        outer.addLayout(bottom)

        self._update_state()

    # --- cards -------------------------------------------------------------
    def _site_card(self) -> QFrame:
        frame, box = _card("Site", "[site]")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.site_edits = {}
        for row, (key, title, hint) in enumerate(_SITE_FIELDS):
            edit = QLineEdit()
            edit.setPlaceholderText(hint)
            edit.setProperty('site_key', key)
            edit.editingFinished.connect(self._on_site_edited)
            grid.addWidget(QLabel(title), 2 * row, 0)
            grid.addWidget(edit, 2 * row, 1)
            error = _error_label()
            grid.addWidget(error, 2 * row + 1, 1)
            self.site_edits[key] = edit
            self._errors[f"site.{key}"] = error
            self._editors[f"site.{key}"] = edit
        grid.setColumnStretch(1, 1)
        box.addLayout(grid)
        self._errors['site'] = _error_label()
        box.addWidget(self._errors['site'])
        return frame

    def _input_card(self) -> QFrame:
        from diive.configs.filetypes import get_filetypes
        from diive.flux.postprocessingchain.site import PARQUET
        frame, box = _card("Input", "[input]")
        box.addWidget(QLabel("Files (glob patterns, relative to the site file)"))
        self.files_list = QListWidget()
        self.files_list.setMaximumHeight(96)
        self.files_list.setToolTip("Double-click a pattern to change it, for example "
                                   "data/eddypro_*_fluxnet_*.csv")
        self.files_list.itemChanged.connect(self._on_file_item_changed)
        box.addWidget(self.files_list)
        self._editors['input.files'] = self.files_list
        row = QHBoxLayout()
        add_files = QPushButton("Add files...")
        add_files.clicked.connect(self._choose_files)
        row.addWidget(add_files)
        add_pattern = QPushButton("Add pattern")
        add_pattern.setToolTip("Add a glob pattern and type it, for example data/*.csv")
        add_pattern.clicked.connect(self._add_pattern)
        row.addWidget(add_pattern)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_pattern)
        row.addWidget(remove)
        row.addStretch(1)
        box.addLayout(row)
        self._errors['input.files'] = _error_label()
        box.addWidget(self._errors['input.files'])

        self.sources_label = QLabel("Files in another format ([[input.source]])")
        box.addWidget(self.sources_label)
        self.sources_table = QTableWidget(0, len(_SOURCE_COLUMNS))
        self.sources_table.setHorizontalHeaderLabels([t for _, t in _SOURCE_COLUMNS])
        self.sources_table.verticalHeader().setVisible(False)
        self.sources_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.sources_table.setMaximumHeight(110)
        self.sources_table.setToolTip(
            "Double-click to change a value. Timestamp is: start, middle or end, the part of the "
            "averaging period that the timestamp gives. Columns: the columns to use, separated "
            "by commas. Add or remove a table in the site file with a text editor.")
        self.sources_table.itemChanged.connect(self._on_source_edited)
        box.addWidget(self.sources_table)
        self.sources_label.setVisible(False)
        self.sources_table.setVisible(False)
        self._errors['input.source'] = _error_label()
        box.addWidget(self._errors['input.source'])
        self._editors['input.source'] = self.sources_table

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.filetype_combo = QComboBox()
        types = sorted(k for k, v in get_filetypes().items() if v.suffix == '.yml')
        self.filetype_combo.addItems([*types, PARQUET])
        self.filetype_combo.setToolTip("diive filetype of the input files, or PARQUET for "
                                       "diive parquet files")
        self.filetype_combo.activated.connect(self._on_filetype_changed)
        grid.addWidget(QLabel("Filetype"), 0, 0)
        grid.addWidget(self.filetype_combo, 0, 1)
        self._errors['input.filetype'] = _error_label()
        grid.addWidget(self._errors['input.filetype'], 1, 1)
        self._editors['input.filetype'] = self.filetype_combo
        self.decisions_edit = QLineEdit()
        self.decisions_edit.setPlaceholderText("decisions.toml, relative to the site file. "
                                               "Empty: no decision file")
        self.decisions_edit.editingFinished.connect(self._on_decisions_edited)
        grid.addWidget(QLabel("Decision file"), 2, 0)
        grid.addWidget(self.decisions_edit, 2, 1)
        self._errors['input.decisions'] = _error_label()
        grid.addWidget(self._errors['input.decisions'], 3, 1)
        self._editors['input.decisions'] = self.decisions_edit
        grid.setColumnStretch(1, 1)
        box.addLayout(grid)

        row = QHBoxLayout()
        self.preview_label = _muted_label("The input is read when files are given.")
        row.addWidget(self.preview_label, stretch=1)
        self.read_btn = QPushButton("Read again")
        self.read_btn.setToolTip("Read the input files again, for example after new files")
        self.read_btn.clicked.connect(self.read_input)
        row.addWidget(self.read_btn)
        box.addLayout(row)
        for key in ('input.derived', 'input'):
            self._errors[key] = _error_label()
            box.addWidget(self._errors[key])
        return frame

    def _roles_card(self) -> QFrame:
        from diive.flux.postprocessingchain.siteedit import SETUP_ROLES
        frame, box = _card("Roles", "[roles]: which column holds which driver, and its unit")
        self.convention_box = QCheckBox("Find the FLUXNET names (USTAR, TA, TA_F, SW_IN, "
                                        "SW_IN_F, VPD, VPD_F, VPD in hPa)")
        self.convention_box.setToolTip("convention = \"fluxnet\". A name also matches with a "
                                       "position qualifier, for example TA_1_1_1.")
        self.convention_box.toggled.connect(self._on_convention_toggled)
        box.addWidget(self.convention_box)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)
        for col, text in enumerate(("Role", "Column", "Unit", "Found in the input")):
            head = QLabel(f"<b>{text}</b>")
            grid.addWidget(head, 0, col)
        self.role_columns, self.role_units, self.role_found = {}, {}, {}
        for i, role in enumerate(SETUP_ROLES):
            r = 1 + 2 * i
            label = QLabel(_ROLE_TITLES[role])
            label.setToolTip(f"Role {role}")
            grid.addWidget(label, r, 0)
            combo = QComboBox()
            combo.setEditable(True)
            combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            combo.setMinimumWidth(170)
            combo.setProperty('role_name', role)
            combo.lineEdit().setProperty('role_name', role)
            combo.activated.connect(self._on_role_edited)
            combo.lineEdit().editingFinished.connect(self._on_role_edited)
            grid.addWidget(combo, r, 1)
            unit = QComboBox()
            unit.setProperty('role_name', role)
            unit.activated.connect(self._on_role_edited)
            grid.addWidget(unit, r, 2)
            found = _muted_label("")
            grid.addWidget(found, r, 3)
            error = _error_label()
            grid.addWidget(error, r + 1, 1, 1, 3)
            self.role_columns[role], self.role_units[role], self.role_found[role] = \
                combo, unit, found
            self._errors[f"roles.{role}"] = error
            self._editors[f"roles.{role}"] = combo
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        box.addLayout(grid)
        self._errors['roles'] = _error_label()
        box.addWidget(self._errors['roles'])
        return frame

    def _flux_card(self) -> QFrame:
        from diive.flux.postprocessingchain.presets import PRESETS
        frame, box = _card("Fluxes", "[flux.*]: one table per flux, named after the flux column")
        row = QHBoxLayout()
        row.addWidget(QLabel("Flux"))
        self.flux_combo = QComboBox()
        self.flux_combo.setMinimumWidth(110)
        self.flux_combo.currentTextChanged.connect(self._on_flux_selected)
        row.addWidget(self.flux_combo)
        add = QPushButton("Add flux...")
        add.clicked.connect(self._choose_add_flux)
        row.addWidget(add)
        self.remove_flux_btn = QPushButton("Remove flux")
        self.remove_flux_btn.clicked.connect(self._remove_flux)
        row.addWidget(self.remove_flux_btn)
        row.addSpacing(16)
        row.addWidget(QLabel("Preset"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("none", None)
        for name in PRESETS:
            self.preset_combo.addItem(name, name)
        self.preset_combo.activated.connect(self._on_preset_changed)
        row.addWidget(self.preset_combo)
        row.addStretch(1)
        box.addLayout(row)
        self.preset_label = _muted_label("")
        box.addWidget(self.preset_label)
        self.flux_problems = _error_label()
        box.addWidget(self.flux_problems)
        self.flux_notes = _muted_label("")
        self.flux_notes.setVisible(False)
        box.addWidget(self.flux_notes)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter the settings, for example ustar or mds")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)
        box.addWidget(self.filter_edit)
        self.settings = QTableWidget(0, 4)
        self.settings.setHorizontalHeaderLabels(["Setting", "Value", "Preset", "Default"])
        self.settings.verticalHeader().setVisible(False)
        self.settings.verticalHeader().setDefaultSectionSize(24)
        self.settings.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                      | QAbstractItemView.EditTrigger.EditKeyPressed
                                      | QAbstractItemView.EditTrigger.AnyKeyPressed)
        header = self.settings.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for col in (1, 2, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        self.settings.itemChanged.connect(self._on_setting_edited)
        box.addWidget(self.settings, stretch=1)
        box.addWidget(_muted_label("Value: double-click to change, as a TOML value (text in "
                                   "quotes). Empty: the preset or the default value. "
                                   "Blue: set in the site file."))
        return frame

    # --- open and create ------------------------------------------------------
    @property
    def path(self) -> Path | None:
        """The site file, None before one is opened."""
        return self._path

    @property
    def text(self) -> str:
        """Text of the site file with the changes that are not saved."""
        return self._text

    @property
    def dirty(self) -> bool:
        """True if the text has changes that are not saved."""
        return self._path is not None and self._text != self._saved

    @property
    def busy(self) -> bool:
        """True while the input is read or the site file is checked."""
        return (self._runner.is_busy or self._input_runner.is_busy
                or self._new_runner.is_busy)

    @property
    def check_result(self):
        """The :class:`SetupCheck` of the last check, None if not checked."""
        return self._check

    def set_folder(self, folder) -> None:
        """Folder that **New site** proposes."""
        self._folder = Path(folder) if folder else None
        self._update_state()

    def set_results_available(self, available: bool) -> None:
        """Show the **Show results** button."""
        self.results_btn.setVisible(available)

    def set_running(self, running: bool) -> None:
        """A run of the run viewer is running: no new run starts."""
        self._running = running
        self._update_state()

    def _ask_discard(self) -> bool:
        if not self.dirty:
            return True
        answer = QMessageBox.question(self, "Site setup", "The site file has changes that are "
                                      "not saved. Discard them?")
        return answer == QMessageBox.StandardButton.Yes

    def _choose_new(self) -> None:
        if not self._ask_discard():
            return
        start = str(self._folder or (self._path.parent if self._path else Path.home()))
        folder = QFileDialog.getExistingDirectory(self, "Folder for the new site", start)
        if not folder:
            return
        site_id, ok = QInputDialog.getText(self, "New site", "Site ID, for example CH-LAE. "
                                           "The site file is then CH-LAE.toml.")
        if not ok:
            return
        data, _ = QFileDialog.getOpenFileNames(
            self, "Input files: fluxes and meteo data (Cancel: empty site file)", folder,
            "Data files (*.csv *.dat *.txt *.parquet);;All files (*)")
        self.create_site(folder, site_id.strip() or None, data)

    def create_site(self, folder, site_id: str | None = None, data=None) -> bool:
        """Write the files for a new site into ``folder`` and open its site file.

        With the input files ``data``, the site file is filled in from them in
        the background. Without them it is the template. Returns False if the
        files exist or the ID is not valid."""
        if data:
            self.new_btn.setEnabled(False)
            self.body.setEnabled(False)
            self.banner_state('busy', "Reading the input files for the new site file...")
            self._new_runner.submit(_new_site_payload, str(folder), site_id,
                                    [str(p) for p in data])
            return True
        from diive.flux.postprocessingchain.sitetemplate import write_site_template
        try:
            paths = write_site_template(folder, site_id=site_id)
        except FileExistsError as err:
            QMessageBox.warning(self, "New site", f"{err}\nOpen the existing site file with "
                                                  f"Open site file.")
            return False
        except (ValueError, OSError) as err:
            QMessageBox.warning(self, "New site", str(err))
            return False
        return self.open_site(paths[0])

    def _on_site_made(self, made) -> None:
        self.new_btn.setEnabled(True)
        self.open_site(made.paths[0])
        lines = ["The site file is filled in from the input files. Compare the values with your site."]
        lines += [f"Missing: {t}" for t in made.missing] + list(made.notes)
        self.setup_note.setText('\n'.join(lines))
        self.setup_note.setVisible(True)

    def _on_new_failed(self, message: str) -> None:
        self.new_btn.setEnabled(True)
        self._update_state()
        QMessageBox.warning(self, "New site", message)

    def _choose_open(self) -> None:
        if not self._ask_discard():
            return
        start = str(self._path.parent if self._path else (self._folder or Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open site file", start,
                                              "Site files (*.toml)")
        if path:
            self.open_site(path)

    def open_site(self, path) -> bool:
        """Open the site file ``path``. Returns False if it cannot be read."""
        from diive.flux.postprocessingchain.siteedit import read_site_text, read_values
        try:
            text = read_site_text(path)
            read_values(text)
        except (ValueError, OSError, UnicodeDecodeError) as err:
            QMessageBox.warning(self, "Open site file", f"Cannot read {path}: {err}")
            return False
        self._runner.cancel()
        self._input_runner.cancel()
        self._path = Path(path).resolve()
        self._folder = self._path.parent
        self._text = self._saved = text
        self.setup_note.setVisible(False)
        self._check = self._checked = None
        self._preview, self._input_note = None, ''
        self._fill()
        self._show_problems()
        self.read_input()
        self._update_state()
        return True

    # --- fill the form ---------------------------------------------------------
    def _values(self) -> dict:
        from diive.flux.postprocessingchain.siteedit import read_values
        try:
            return read_values(self._text)
        except ValueError:
            return {}

    def _fill(self) -> None:
        """Fill every control from the text."""
        raw = self._values()
        self._filling = True
        try:
            site = raw.get('site') or {}
            for key, edit in self.site_edits.items():
                value = site.get(key)
                if key == 'id' or value is None:
                    text = '' if value is None else str(value)
                else:
                    text = _setting_text(value)
                edit.setText('' if text == 'nan' else text)
            inp = raw.get('input') or {}
            files = inp.get('files') or []
            self.files_list.clear()
            for pattern in ([files] if isinstance(files, str) else files):
                self._add_list_item(str(pattern))
            idx = self.filetype_combo.findText(str(inp.get('filetype', '')))
            if idx >= 0:
                self.filetype_combo.setCurrentIndex(idx)
            self.decisions_edit.setText(str(inp.get('decisions', '')))
            self._fill_sources(inp.get('source'))
            roles = raw.get('roles')
            self.convention_box.setChecked(bool(roles) and roles.get('convention') == 'fluxnet')
            current = self.flux_combo.currentText()
            self.flux_combo.blockSignals(True)
            self.flux_combo.clear()
            self.flux_combo.addItems(list(raw.get('flux') or {}))
            idx = self.flux_combo.findText(current)
            self.flux_combo.setCurrentIndex(max(idx, 0))
            self.flux_combo.blockSignals(False)
        finally:
            self._filling = False
        self._fill_roles()
        self._fill_flux()

    def _fill_sources(self, sources) -> None:
        """One row per ``[[input.source]]`` table. Without one, the table is hidden."""
        sources = [s for s in sources if isinstance(s, dict)] if isinstance(sources, list) else []
        self.sources_table.setRowCount(len(sources))
        for row, source in enumerate(sources):
            for col, (key, _) in enumerate(_SOURCE_COLUMNS):
                value = source.get(key, '')
                fixed = key == 'timestamp_is' and 'filetype' in source
                if fixed:
                    value = f"as {source['filetype']}"
                item = QTableWidgetItem(', '.join(map(str, value)) if isinstance(value, list)
                                        else str(value))
                if fixed:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.sources_table.setItem(row, col, item)
        self.sources_label.setVisible(bool(sources))
        self.sources_table.setVisible(bool(sources))

    def _add_list_item(self, text: str) -> QListWidgetItem:
        item = QListWidgetItem(text)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        self.files_list.addItem(item)
        return item

    def _fill_roles(self) -> None:
        """Columns, units and matches of the roles."""
        from diive.flux.postprocessingchain.siteedit import role_rows
        raw = self._values()
        columns = self._preview.columns if self._preview is not None else None
        convention = (raw.get('roles') or {}).get('convention')
        self._filling = True
        try:
            for row in role_rows(raw.get('roles'), columns):
                combo = self.role_columns[row.role]
                combo.clear()
                combo.addItem('')
                if convention:
                    combo.addItem(NO_COLUMN)
                combo.addItems(list(columns or ()))
                combo.setCurrentText(NO_COLUMN if row.column is None else row.column)
                combo.lineEdit().setPlaceholderText(
                    f"FLUXNET name {row.convention_name}" if row.convention_name
                    else "column of the input")
                unit = self.role_units[row.role]
                unit.clear()
                unit.addItems(list(row.units))
                unit.setCurrentText(row.unit)
                found = self.role_found[row.role]
                if row.problem:
                    found.setText(row.problem)
                    found.setStyleSheet(f"QLabel {{ color: {_RED}; }}"
                                        + theme.manager.tooltip_qss())
                else:
                    found.setText(row.found if row.found else
                                  ("not found" if columns is not None and (row.column or
                                                                          row.convention_name)
                                   else ""))
                    found.setStyleSheet(f"QLabel {{ color: {_MUTED if not row.found else _INK}; }}"
                                        + theme.manager.tooltip_qss())
        finally:
            self._filling = False

    def _fill_flux(self) -> None:
        """Preset and settings table of the selected flux."""
        from diive.flux.postprocessingchain.presets import PRESETS
        from diive.flux.postprocessingchain.siteedit import flux_rows
        name = self.flux_combo.currentText()
        table = ((self._values().get('flux') or {}).get(name) or {}) if name else {}
        preset = table.get('preset')
        self._filling = True
        try:
            idx = self.preset_combo.findData(preset) if preset in PRESETS else 0
            self.preset_combo.setCurrentIndex(max(idx, 0))
            self.preset_label.setText(PRESETS[preset].description if preset in PRESETS else
                                      "No preset: every setting has its default value, or the "
                                      "value of the site file.")
            rows = flux_rows(name, table) if name else []
            self._flux_fields = []
            self.settings.clearSpans()
            self.settings.setRowCount(0)
            level = None
            bold = QFont()
            bold.setBold(True)
            for row in rows:
                if row.level != level:
                    level = row.level
                    r = self.settings.rowCount()
                    self.settings.insertRow(r)
                    item = QTableWidgetItem(f"{level}  {_LEVEL_TITLES.get(level, '')}")
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    item.setFont(bold)
                    item.setBackground(QBrush(QColor(_LEVEL_BG)))
                    self.settings.setItem(r, 0, item)
                    self.settings.setSpan(r, 0, 1, 4)
                    self._flux_fields.append(None)
                r = self.settings.rowCount()
                self.settings.insertRow(r)
                self._flux_fields.append(row.name)
                cells = [QTableWidgetItem(row.name),
                         QTableWidgetItem('' if row.value is None else _setting_text(row.value)),
                         QTableWidgetItem('' if row.preset is None else _setting_text(row.preset)),
                         QTableWidgetItem(_setting_text(row.default))]
                tip = (f"{row.help}\nThe run uses: {_setting_text(row.effective) or '(none)'}"
                       if row.help else f"The run uses: {_setting_text(row.effective) or '(none)'}")
                for col, item in enumerate(cells):
                    if col != 1:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if col >= 2:
                        item.setForeground(QBrush(QColor(_MUTED)))
                    item.setToolTip(tip)
                    self.settings.setItem(r, col, item)
                if row.value is not None:
                    cells[1].setBackground(QBrush(QColor(_SET_BG)))
            self._mark_flux_problems()
        finally:
            self._filling = False
        self._apply_filter(self.filter_edit.text())
        self.remove_flux_btn.setEnabled(bool(name))
        self.preset_combo.setEnabled(bool(name))

    def _apply_filter(self, text: str) -> None:
        text = text.strip().lower()
        level_visible = False
        for r in range(len(self._flux_fields) - 1, -1, -1):
            field = self._flux_fields[r]
            if field is None:
                self.settings.setRowHidden(r, not level_visible)
                level_visible = False
                continue
            show = not text or text in field.lower()
            self.settings.setRowHidden(r, not show)
            level_visible = level_visible or show

    # --- edits -------------------------------------------------------------------
    def _apply(self, table: str, values: dict) -> bool:
        """Write ``values`` into ``table`` of the text. Returns False on an error."""
        from diive.flux.postprocessingchain.siteedit import set_values
        try:
            self._text = set_values(self._text, table, values)
        except (ValueError, TypeError) as err:
            QMessageBox.warning(self, "Site setup", str(err))
            return False
        self._update_state()
        return True

    def _on_site_edited(self) -> None:
        if self._filling or self._path is None:
            return
        edit = self.sender()
        key = edit.property('site_key')
        self.set_site_value(key, edit.text())

    def set_site_value(self, key: str, text: str) -> bool:
        """Set ``[site] key`` from typed ``text``. Empty text writes the
        placeholder of the template. Returns False if the text is not valid."""
        from diive.flux.postprocessingchain.site import parse_setting
        text = text.strip()
        self.site_edits[key].setText(text)
        error = self._errors[f"site.{key}"]
        if key == 'id':
            value = text
        elif not text:
            value = float('nan')
        else:
            try:
                value = parse_setting(text)
            except ValueError:
                value = None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                self._set_error(f"site.{key}", ["Type a number."])
                return False
        error.setVisible(False)
        return self._apply('site', {key: value})

    def _files(self) -> list[str]:
        return [self.files_list.item(i).text().strip() for i in range(self.files_list.count())
                if self.files_list.item(i).text().strip()]

    def _write_files(self) -> None:
        if self._apply('input', {'files': self._files()}):
            self.read_input()

    def _on_file_item_changed(self, _item) -> None:
        if not self._filling:
            self._write_files()

    def _choose_files(self) -> None:
        if self._path is None:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Input files", str(self._path.parent))
        if paths:
            self.add_files(paths)

    def add_files(self, paths) -> None:
        """Add files (or glob patterns) to ``[input] files``. A file in the
        folder of the site file, or below it, is written relative to it."""
        from diive.flux.postprocessingchain.siteedit import relative_pattern
        self._filling = True
        try:
            for p in paths:
                text = relative_pattern(self._path, p) if Path(p).exists() else str(p)
                if text not in self._files():
                    self._add_list_item(text)
        finally:
            self._filling = False
        self._write_files()

    def _add_pattern(self) -> None:
        if self._path is None:
            return
        self._filling = True
        try:
            item = self._add_list_item("data/*.csv")
        finally:
            self._filling = False
        self.files_list.setCurrentItem(item)
        self.files_list.editItem(item)

    def _remove_pattern(self) -> None:
        row = self.files_list.currentRow()
        if row >= 0:
            self._filling = True
            try:
                self.files_list.takeItem(row)
            finally:
                self._filling = False
            self._write_files()

    def _on_source_edited(self, item) -> None:
        if not self._filling:
            self.set_source_value(item.row(), _SOURCE_COLUMNS[item.column()][0], item.text())

    def set_source_value(self, number: int, key: str, text: str) -> bool:
        """Write ``files``, ``timestamp_is`` or ``columns`` of one
        ``[[input.source]]`` table, 0 for the first one. An empty text for
        ``columns`` uses all columns."""
        from diive.flux.postprocessingchain.siteedit import set_source
        value = text.strip()
        if key != 'timestamp_is':
            value = [t.strip() for t in text.split(',') if t.strip()] or None
        try:
            self._text = set_source(self._text, number, {key: value})
        except ValueError as err:
            QMessageBox.warning(self, "Site setup", str(err))
            self._fill()  # show the old value again
            return False
        self._update_state()
        self.read_input()
        return True

    def _on_filetype_changed(self, _idx: int) -> None:
        if self._path is not None and self._apply('input', {
                'filetype': self.filetype_combo.currentText()}):
            self.read_input()

    def set_filetype(self, filetype: str) -> None:
        """Select ``filetype`` and write it into ``[input]``."""
        self.filetype_combo.setCurrentText(filetype)
        self._on_filetype_changed(self.filetype_combo.currentIndex())

    def _on_decisions_edited(self) -> None:
        if self._filling or self._path is None:
            return
        self._apply('input', {'decisions': self.decisions_edit.text().strip() or None})

    def _on_convention_toggled(self, checked: bool) -> None:
        if self._filling or self._path is None:
            return
        if self._apply('roles', {'convention': 'fluxnet' if checked else None}):
            self._fill_roles()

    def _on_role_edited(self, *_args) -> None:
        if self._filling or self._path is None:
            return
        role = self.sender().property('role_name')
        combo = self.role_columns[role]
        self.set_role(role, combo.currentText(), self.role_units[role].currentText())

    def set_role(self, role: str, column: str, unit: str | None = None) -> bool:
        """Set a role: ``column`` (``''``: not named, :data:`NO_COLUMN`: removed)
        and its unit (None: the default unit)."""
        from diive.flux.postprocessingchain.siteedit import role_value
        convention = (self._values().get('roles') or {}).get('convention')
        column = column.strip()
        value = role_value(role, False if column == NO_COLUMN else column, unit or None,
                           convention)
        old = (self._values().get('roles') or {}).get(role)
        if value == old or (value is None and old is None):
            return True
        ok = self._apply('roles', {role: value})
        self._fill_roles()
        return ok

    # --- fluxes --------------------------------------------------------------------
    def _on_flux_selected(self, _name: str) -> None:
        if not self._filling:
            self._fill_flux()

    def _choose_add_flux(self) -> None:
        if self._path is None:
            return
        known = set(self._values().get('flux') or {})
        columns = [c for c in (self._preview.columns if self._preview else ()) if c not in known]
        first = [c for c in ('FC', 'LE', 'H', 'FCH4', 'FN2O') if c in columns]
        items = first + [c for c in columns if c not in first]
        name, ok = QInputDialog.getItem(self, "Add flux", "Flux column", items or ['FC'], 0, True)
        if ok and name.strip():
            self.add_flux(name.strip())

    def add_flux(self, name: str, preset: str | None = 'diive') -> bool:
        """Add a ``[flux.<name>]`` table with ``preset`` and select it."""
        from diive.flux.postprocessingchain.siteedit import add_flux
        try:
            self._text = add_flux(self._text, name, preset=preset)
        except ValueError as err:
            QMessageBox.warning(self, "Add flux", str(err))
            return False
        self._fill()
        self.flux_combo.setCurrentText(name)
        self._update_state()
        return True

    def _remove_flux(self) -> None:
        from diive.flux.postprocessingchain.siteedit import remove_flux
        name = self.flux_combo.currentText()
        if not name:
            return
        answer = QMessageBox.question(self, "Remove flux", f"Remove the table [flux.{name}] "
                                      f"and its settings from the site file?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self._text = remove_flux(self._text, name)
        except ValueError as err:
            QMessageBox.warning(self, "Remove flux", str(err))
            return
        self._fill()
        self._update_state()

    def _on_preset_changed(self, _idx: int) -> None:
        name = self.flux_combo.currentText()
        if self._filling or not name:
            return
        if self._apply(f"flux.{name}", {'preset': self.preset_combo.currentData()}):
            self._fill_flux()

    def set_preset(self, preset: str | None) -> None:
        """Set the preset of the selected flux (None: no preset)."""
        self.preset_combo.setCurrentIndex(max(self.preset_combo.findData(preset), 0))
        self._on_preset_changed(self.preset_combo.currentIndex())

    def _on_setting_edited(self, item) -> None:
        if self._filling or item.column() != 1:
            return
        field = self._flux_fields[item.row()]
        if field is not None:
            self.set_flux_value(field, item.text())

    def set_flux_value(self, field: str, text: str) -> bool:
        """Set ``field`` of the selected flux from typed TOML ``text``
        (empty: remove the key). Returns False if the text is not valid."""
        from diive.flux.postprocessingchain.site import parse_setting
        name = self.flux_combo.currentText()
        row = self._flux_fields.index(field)
        item = self.settings.item(row, 1)
        try:
            value = parse_setting(text)
        except ValueError as err:
            self._filling = True
            try:
                item.setText(text)
                item.setBackground(QBrush(QColor(_PROBLEM_BG)))
                item.setToolTip(str(err))
            finally:
                self._filling = False
            return False
        if not self._apply(f"flux.{name}", {field: value}):
            return False
        self._fill_flux()
        return True

    # --- check, save, run ------------------------------------------------------
    def _until(self) -> str | None:
        return self.until_combo.currentData() or None

    def read_input(self) -> None:
        """Read the input files in the background, for the columns."""
        if self._path is None:
            return
        inp = self._values().get('input') or {}
        files = self._files()
        if not files:
            self._preview, self._input_note = None, ''
            self.preview_label.setText("Add the input files. Their columns are then read.")
            self._fill_roles()
            return
        self.preview_label.setText("Reading the input files...")
        derived = inp.get('derived') if isinstance(inp.get('derived'), dict) else {}
        self._input_runner.submit(_read_input_payload, str(self._path), files,
                                  self.filetype_combo.currentText(), derived,
                                  inp.get('source') or [])

    def _on_input_read(self, payload) -> None:
        path, preview = payload
        if self._path is None or str(self._path) != path:
            return
        self._preview, self._input_note = preview, ''
        self.preview_label.setText(preview.text())
        self.preview_label.setStyleSheet(f"QLabel {{ color: {_INK}; }}"
                                         + theme.manager.tooltip_qss())
        self._fill_roles()

    def _on_input_failed(self, message: str) -> None:
        self._preview, self._input_note = None, message
        self.preview_label.setText(f"Cannot read the input: {message}")
        self.preview_label.setStyleSheet(f"QLabel {{ color: {_RED}; }}"
                                         + theme.manager.tooltip_qss())
        self._fill_roles()

    @property
    def columns(self) -> tuple:
        """Columns of the input, empty before it is read."""
        return self._preview.columns if self._preview is not None else ()

    def check(self) -> None:
        """Check the text in the background, as diive fluxchain check does."""
        if self._path is None:
            return
        self.banner_state('busy', "Checking the site file and reading its input...")
        self._runner.submit(_check_payload, str(self._path), self._text, self._until())

    def _on_checked(self, payload) -> None:
        path, text, check = payload
        if self._path is None or str(self._path) != path:
            return
        self._check, self._checked = check, text
        self._show_problems()
        self._update_state()

    def _on_check_failed(self, message: str) -> None:
        self._check = self._checked = None
        self._show_problems()
        self.banner_state('problem', f"The check stopped: {message}")

    def _set_error(self, key: str, texts: list) -> None:
        label = self._errors.get(key)
        if label is not None:
            if '.' in key:  # the label of one value
                texts = [_field_text(t) for t in texts]
            label.setText('\n'.join(texts))
            label.setVisible(bool(texts))
        editor = self._editors.get(key)
        if editor is not None:
            name = type(editor).__name__
            editor.setStyleSheet((f"{name} {{ border: 1px solid {_RED}; }}" if texts else '')
                                 + theme.manager.tooltip_qss())

    def error_text(self, key: str) -> str:
        """Text of the problem shown next to ``key`` (``''`` if none), for
        ``'site.lat'``, ``'input.files'``, ``'roles.ta_f'``, ``'flux.FC'``
        (the problems of the flux) or ``'flux.FC.<field>'`` (the tooltip of
        its value)."""
        if key.startswith('flux.') and key.count('.') >= 2:
            name, field = key[5:].rsplit('.', 1)
            if name != self.flux_combo.currentText() or field not in self._flux_fields:
                return ''
            item = self.settings.item(self._flux_fields.index(field), 1)
            return item.toolTip() if item.background().color() == QColor(_PROBLEM_BG) else ''
        if key.startswith('flux.'):
            return self.flux_problems.text() if key[5:] == self.flux_combo.currentText() else ''
        label = self._errors.get(key)
        return label.text() if label is not None and label.isVisibleTo(self) else ''

    def _show_problems(self) -> None:
        """Show the problems of the last check next to their values."""
        check = self._check
        problems = check.problems if check is not None else ()
        by_key = {}
        for p in problems:
            by_key.setdefault(p.key, []).append(p.text)
        shown = {k for k in by_key if k in self._errors or k.startswith('flux.')}
        for key in ('site', 'input', 'roles'):
            # A key without a label of its own goes to the label of its table
            for k in list(by_key):
                if k.startswith(f"{key}.") and k not in shown:
                    by_key.setdefault(key, []).extend(by_key[k])
                    shown.add(k)
        for k in [k for k in by_key if k not in shown]:
            by_key.setdefault('', []).extend(by_key[k])
        for key in self._errors:
            self._set_error(key, by_key.get(key, []))
        self._fill_flux()

    def _mark_flux_problems(self) -> None:
        """Problems and notes of the selected flux: above the table and on
        the rows of their settings."""
        name = self.flux_combo.currentText()
        check = self._check
        own, notes = [], []
        if check is not None and name:
            for p in check.problems:
                if p.key == f"flux.{name}":
                    own.append(p.text)
                elif p.key.startswith(f"flux.{name}."):
                    field = p.key.rsplit('.', 1)[1]
                    own.append(p.text)
                    if field in self._flux_fields:
                        r = self._flux_fields.index(field)
                        for col in range(2):
                            self.settings.item(r, col).setBackground(QBrush(QColor(_PROBLEM_BG)))
                        self.settings.item(r, 1).setToolTip(p.text)
                        self.settings.item(r, 0).setForeground(QBrush(QColor(_RED)))
            notes = [p.text for p in check.notes if p.key == f"flux.{name}"]
            others = sorted({p.key.split('.')[1] for p in check.problems
                             if p.key.startswith('flux.') and p.key.split('.')[1] != name})
            if others:
                own.append(f"Other fluxes with problems: {', '.join(others)}.")
        self.flux_problems.setText('\n'.join(own))
        self.flux_problems.setVisible(bool(own))
        self.flux_notes.setText('\n'.join(f"Note: {n}" for n in notes))
        self.flux_notes.setVisible(bool(notes))

    def _show_check_text(self) -> None:
        if self._check is None:
            return
        box = QMessageBox(self)
        box.setWindowTitle("Check output")
        box.setText("Output of the check (as diive fluxchain check). The problems are also "
                    "shown next to their values.")
        box.setDetailedText(self._check.text)
        box.exec()

    def save(self) -> bool:
        """Write the text to the site file. Returns False on an error."""
        from diive.flux.postprocessingchain.siteedit import save_site_text
        if self._path is None:
            return False
        try:
            save_site_text(self._path, self._text)
        except (ValueError, OSError) as err:
            QMessageBox.warning(self, "Save", str(err))
            return False
        self._saved = self._text
        self._update_state()
        return True

    def run(self) -> bool:
        """Save the site file and ask the run viewer to run it. Returns False
        if the run was not requested."""
        if self._path is None or self._running or not self.save():
            return False
        self.runRequested.emit(str(self._path), self._until() or '')
        return True

    # --- state ---------------------------------------------------------------------
    def banner_state(self, state: str, text: str) -> None:
        """Show ``text`` in the banner: ``'ok'``, ``'problem'``, ``'busy'`` or ``'info'``."""
        colors = {'ok': ('#E8F5E9', _GREEN), 'problem': ('#FFEBEE', _RED),
                  'busy': ('#ECEFF1', _INK), 'info': ('#ECEFF1', _INK)}
        bg, fg = colors.get(state, colors['info'])
        self.banner.setStyleSheet(f"QLabel {{ background: {bg}; color: {fg}; padding: 6px 10px;"
                                  f" border-radius: 6px; }}" + theme.manager.tooltip_qss())
        self.banner.setText(text)

    def _update_state(self) -> None:
        has = self._path is not None
        self.body.setEnabled(has)
        for btn in (self.check_btn, self.save_btn):
            btn.setEnabled(has)
        self.save_btn.setEnabled(self.dirty)
        self.details_btn.setEnabled(self._check is not None)
        self.run_btn.setEnabled(has and not self._running)
        self.run_btn.setToolTip("A run is running." if self._running else
                                "Save the site file and run it (diive fluxchain run). The run "
                                "viewer shows the run and then its result folder.")
        self.dirty_label.setText("Changes not saved" if self.dirty else "")
        if has:
            self.title.setText(self._values().get('site', {}).get('id') or "New site")
            self.path_label.setText(f"  ·  {self._path}")
        else:
            self.title.setText("Site setup")
            self.path_label.setText(f"  ·  new site in {self._folder}" if self._folder else "")
        if not has:
            self.banner_state('info', "Make a new site with New site, or open a site file.")
        elif self._runner.is_busy:
            return
        elif self._check is None:
            self.banner_state('info', "Fill in the values, then press Check.")
        elif self._checked != self._text:
            self.banner_state('info', "Changed since the last check. Press Check again.")
        elif self._check.ok and self._check.warnings:
            self.banner_state('info', "Ready to run, but the results can be wrong. "
                                      + ' '.join(self._check.warnings))
        elif self._check.ok:
            self.banner_state('ok', "Ready to run. Save and run, or change more values.")
        else:
            n = len(self._check.problems)
            self.banner_state('problem', f"{n} problem{'s' if n != 1 else ''}. Each is shown "
                                         f"next to its value. Correct them, then press Check "
                                         f"again.")
