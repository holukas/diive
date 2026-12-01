"""
GUI.TABS.FOOTPRINT: FLUX FOOTPRINT TAB
======================================

Flux ▸ Flux footprint. The footprint of one set of conditions (Kljun et al.
2015): enter measurement height, roughness, boundary-layer height, Obukhov
length, sigma_v, u* and optionally a wind direction, and the map with its
source-area contours and the crosswind-integrated profile update as the values
change. The tab needs no loaded data. Under stable conditions the tab can
estimate the boundary-layer height from u*, L and latitude (Eq. B1 of Kljun et
al. 2015, ``dv.flux.lowres.boundarylayer.blh_stable``). Under unstable
conditions one record cannot give it, and the tab says so.

The mode "Climatology from data" calculates the footprint climatology of the
loaded dataset (``dv.flux.ffp_climatology_from_data``) for a date range and a
record filter.
The boundary-layer height is a constant, a column, or estimated per record with
``dv.flux.boundary_layer_height`` (site from Project settings). It runs only on
Calculate, on its own worker thread, and the last result stays available as
``FootprintTab.climatology``.

All computation is library work (``dv.flux.ffp_footprint``,
``dv.flux.ffp_climatology_from_data``) and all drawing is ``dv.plotting.FootprintPlot``.
The tab collects the values, runs the model on a worker thread and lays out the
panels (strict GUI<->library separation). The column names are guessed by
``ffp_input_columns`` and the scripts come from ``ffp_footprint_to_code`` and
``ffp_climatology_to_code``.

Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple
two-dimensional parameterisation for Flux Footprint Prediction (FFP).
Geoscientific Model Development, 8(11), 3695-3713.
https://doi.org/10.5194/gmd-8-3695-2015

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import math
import os

import pandas as pd
from PySide6.QtCore import QDate, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import Shiboken

from diive.core.metadata import ATTRS_KEY, DERIVED, provenance_attr
from diive.flux.lowres.codegen import ffp_climatology_to_code, ffp_footprint_to_code
from diive.flux.lowres.footprint import FFP_DOMAIN_PER_ZM, ffp_input_columns
from diive.gui import site, theme
from diive.gui.tabs.base import DiiveTab
from diive.gui.tabs.overview import HeroBand
from diive.gui.widgets.column_picker import NONE_ITEM, ColumnPicker
from diive.gui.widgets.copy_button import CopyPythonButton
from diive.gui.widgets.debounce import Debouncer
from diive.gui.widgets.mpl_canvas import MplCanvas
from diive.gui.widgets.project_offset import format_utc_offset, project_utc_offset
from diive.gui.widgets.tab_chrome import build_titlebar, list_header
from diive.gui.widgets.variable_panel import VariablePanel
from diive.gui.widgets.worker import LatestRunner

_C_MUTED = "#6B7780"

#: Hero band before the first result and after a failed run: the same slots as a
#: result, so the band keeps its height.
_HERO_PLACEHOLDER = [(name, "—", "") for name in
                     ("PEAK", "80 % CONTOUR", "80 % ALONG WIND", "zm / L")]

#: Roughness combo label -> which input it enables.
_ROUGHNESS = {"Roughness length z0": "z0", "Mean wind speed": "umean"}

_MODE_SINGLE = "Single record"
_MODE_CLIM = "Climatology from data"

#: Hero band of the climatology mode without a result, as _HERO_PLACEHOLDER.
_CLIM_HERO_PLACEHOLDER = [(name, "—", "") for name in
                          ("FOOTPRINTS", "SKIPPED", "PEAK", "80 % CONTOUR")]

#: Record filter label -> ``records`` of ``ffp_climatology_from_data``.
_RECORDS = {"All records": "all", "Daytime": "daytime", "Nighttime": "nighttime",
            "Unstable (L < 0)": "unstable", "Stable (L > 0)": "stable"}

_H_CONSTANT = "Constant"
_H_COLUMN = "Column"
_H_ESTIMATE = "Estimate from data"

#: Column pickers of the climatology. The names are guessed by the library
#: (``ffp_input_columns``), so the needles here only fill the spec.
_TURB_SPECS = [
    {"key": "ustar", "label": "u*", "needle": "USTAR", "optional": True,
     "tip": "Friction velocity (m s-1)."},
    {"key": "ol", "label": "Obukhov length L", "needle": "MO_LENGTH", "optional": True,
     "tip": "Obukhov length (m)."},
    {"key": "sigmav", "label": "sigma_v", "needle": "V_SIGMA", "optional": True,
     "tip": "Standard deviation of the lateral wind velocity (m s-1), or its "
            "variance (tick the box below)."},
    {"key": "wind_dir", "label": "Wind direction", "needle": "WD", "optional": True,
     "tip": "Wind direction (degrees, 0-360)."},
    {"key": "umean", "label": "Wind speed", "needle": "WS", "optional": True,
     "tip": "Mean wind speed at zm (m s-1)."},
]
_H_SPECS = [
    {"key": "h", "label": "h column", "needle": "BLH", "optional": True,
     "tip": "Boundary-layer height (m)."},
    {"key": "heat_flux", "label": "Sensible heat H", "needle": "H", "optional": True,
     "tip": "Sensible heat flux (W m-2), positive upwards."},
    {"key": "ta", "label": "Air temp. (degC)", "needle": "TA_EP", "optional": True,
     "tip": "Air temperature in degC."},
    {"key": "pa", "label": "Pressure (kPa)", "needle": "PA_EP", "optional": True,
     "tip": "Air pressure in kPa. Optional: without it, 101.325 kPa."},
]


class _Signals(QObject):
    """Qt signal host (DiiveTab is a plain ABC, not a QObject)."""
    features_created = Signal(object)

_CITATION = ("Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple "
             "two-dimensional parameterisation for Flux Footprint Prediction (FFP). "
             "Geoscientific Model Development, 8(11), 3695-3713. "
             "https://doi.org/10.5194/gmd-8-3695-2015")


def _spin(lo: float, hi: float, value: float, decimals: int, step: float,
          suffix: str, tip: str) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    w.setSuffix(suffix)
    w.setToolTip(tip)
    w.setKeyboardTracking(False)  # one update per entered value, not per digit
    return w


class FootprintTab(DiiveTab):
    """Flux footprint of one set of conditions or climatology of the data (Kljun et al. 2015)."""

    title = "Flux footprint"
    intro = ("Flux footprint after Kljun et al. (2015). Single record: the map and the "
             "profile update when a value changes. Climatology from data: the mean "
             "footprint of the loaded records, on Calculate.")

    # --- build ---------------------------------------------------------
    def build(self) -> QWidget:
        self._plot = None  # FootprintPlot of the last successful run
        # h typed in before "Estimate h" wrote its estimate into the box, restored when
        # the estimate ends, and the estimate as the box shows it (L486)
        self._h_entered = None
        self._h_estimate_shown = None
        self._df = None  # loaded dataset, for the climatology
        self._data_range = None  # first and last day of the dataset
        self._seed_cols = None  # columns the pickers were last seeded with
        #: Last climatology run: dict with ``plot`` (FootprintPlot of the
        #: FFPClimatology), ``n_in`` (records that went in), ``h`` (estimated
        #: boundary-layer height or None) and ``req`` (the inputs). Kept while the
        #: single mode is shown.
        self._clim = None
        self._sig = _Signals()
        #: Bound signal the main window connects to (Add h to dataset).
        self.featuresCreated = self._sig.features_created

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.copy_btn = CopyPythonButton(self._python_code)
        outer.addLayout(build_titlebar(self.title, self.copy_btn))

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_controls())
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        self.status = QLabel(self.intro)
        self.status.setStyleSheet("padding: 6px 10px; color: #444;")
        self.status.setWordWrap(True)
        rl.addWidget(self.status)
        self.hero = HeroBand("FFP", "#EDE7F6", "#4527A0")
        self._hero_metrics = None
        self._set_hero(_HERO_PLACEHOLDER)
        rl.addWidget(self.hero)
        self.canvas = MplCanvas()
        rl.addWidget(self.canvas, stretch=1)
        # Map beside or above the profile panels, by canvas shape (see _map_on_top_fits)
        self._map_on_top = False
        self._arrange_timer = QTimer(root)
        self._arrange_timer.setSingleShot(True)
        self._arrange_timer.setInterval(150)
        self._arrange_timer.timeout.connect(self._rearrange)
        self._clim_render_timer = QTimer(root)
        self._clim_render_timer.setSingleShot(True)
        self._clim_render_timer.setInterval(0)
        self._clim_render_timer.timeout.connect(self._render_clim_after_layout)
        self.canvas.mpl_connect("resize_event", self._on_canvas_resize)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        # The variable list of the climatology, left of the controls
        splitter.insertWidget(0, self._build_varhost())
        splitter.setStretchFactor(0, 0)
        outer.addWidget(splitter)

        self._runner = LatestRunner()
        self._runner.done.connect(self._on_done)
        self._runner.failed.connect(self._on_failed)
        self._debounce = Debouncer(root, self._request)
        # Only the model inputs rerun the model; the display controls redraw the last
        # result and the highlight rebuilds only the plot object (L455)
        drawing = {"source_area", "show_profile", "show_rings", "show_labels"}
        for key, w in self._state_controls().items():
            if key in drawing:
                continue
            for name in ("valueChanged", "toggled", "currentTextChanged", "editingFinished"):
                sig = getattr(w, name, None)
                if sig is not None:
                    sig.connect(self._debounce.trigger)
                    break
        for w in (self.show_profile, self.show_rings, self.show_labels):
            w.toggled.connect(self._redraw)
        self.source_area.valueChanged.connect(self._rehighlight)

        # Climatology: runs on Calculate, its own runner so a slow run does not
        # hold up the single mode
        self._clim_runner = LatestRunner()
        self._clim_runner.done.connect(self._on_clim_done)
        self._clim_runner.failed.connect(self._on_clim_failed)
        for w in self._clim_controls().values():
            for name in ("valueChanged", "toggled", "currentTextChanged", "editingFinished"):
                sig = getattr(w, name, None)
                if sig is not None:
                    sig.connect(self._mark_clim_stale)
                    break
        for w in (self.date_start, self.date_end):
            w.dateChanged.connect(self._mark_clim_stale)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.h_source.currentTextChanged.connect(self._apply_h_source)
        self.domain_auto.toggled.connect(self._apply_domain_auto)
        self.zm.valueChanged.connect(self._apply_domain_auto)
        site.manager.changed.connect(self._show_site)
        self._show_site()
        self._apply_domain_auto()
        self._apply_h_source()
        self._apply_mode()

        self._apply_roughness_mode()
        self._request()
        return root

    def _build_controls(self) -> QWidget:
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(10, 6, 10, 6)

        intro = QLabel(self.intro)
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {_C_MUTED};")
        v.addWidget(intro)

        mode_form = QFormLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([_MODE_SINGLE, _MODE_CLIM])
        self.mode_combo.setToolTip("Single record: the footprint of typed-in values. "
                                   "Climatology from data: the mean footprint of the "
                                   "records of the loaded dataset.")
        mode_form.addRow("Mode", self.mode_combo)
        v.addLayout(mode_form)

        site = QGroupBox("Measurement and surface")
        sf = QFormLayout(site)
        self.zm = _spin(0.1, 1000, 20, 2, 0.5, " m",
                        "Measurement height above displacement height, z - d.")
        self.rough_combo = QComboBox()
        self.rough_combo.addItems(list(_ROUGHNESS))
        self.rough_combo.setToolTip("Give the roughness length or the mean wind speed. "
                                    "The model needs one of the two.")
        self.rough_combo.currentTextChanged.connect(self._apply_roughness_mode)
        self.z0 = _spin(0.0001, 10, 0.1, 4, 0.01, " m", "Roughness length.")
        self.umean = _spin(0.01, 50, 3, 2, 0.1, " m s-1", "Mean wind speed at zm.")
        self.rslayer = QCheckBox("Allow roughness sublayer")
        self.rslayer.setToolTip("Also calculate the footprint when zm lies in the roughness "
                                "sublayer (zm <= 12.5 z0). The model then gives only a "
                                "rough estimate.")
        sf.addRow("Height zm", self.zm)
        sf.addRow("Roughness from", self.rough_combo)
        sf.addRow("z0", self.z0)
        sf.addRow("Wind speed", self.umean)
        sf.addRow(self.rslayer)
        self._site_form = sf
        v.addWidget(site)

        atm = QGroupBox("Atmosphere")
        af = QFormLayout(atm)
        self.h = _spin(10.1, 10000, 1500, 0, 50, " m", "Boundary-layer height, above 10 m.")
        self.ol = _spin(-100000, 100000, -50, 1, 10, " m",
                        "Obukhov length. Negative is unstable, positive stable, a large "
                        "absolute value near-neutral. zm / L must be above -15.5.")
        self.sigmav = _spin(0.01, 10, 0.6, 2, 0.05, " m s-1",
                            "Standard deviation of the lateral wind velocity.")
        self.ustar = _spin(0.11, 5, 0.4, 2, 0.05, " m s-1", "Friction velocity, above 0.1.")
        self.estimate_h = QCheckBox("Estimate h from u*, L and latitude")
        self.estimate_h.setToolTip(
            "Stable conditions (L > 0): h after Nieuwstadt (1981), Eq. B1 of Kljun et al. "
            "(2015). Unstable conditions (L < 0): h cannot be estimated from one record "
            "and stays as entered.")
        self.lat = _spin(-90, 90, 47, 2, 0.5, " deg",
                         "Latitude of the site (degrees north), for the Coriolis parameter "
                         "of the estimate.")
        self.lat.setEnabled(False)
        self.estimate_h.toggled.connect(self.lat.setEnabled)
        self.h_note = QLabel()
        self.h_note.setWordWrap(True)
        self.h_note.setStyleSheet(f"color: {_C_MUTED}; font-size: 11px;")
        self.h_note.setVisible(False)
        af.addRow("Boundary layer h", self.h)
        af.addRow(self.estimate_h)
        af.addRow("Latitude", self.lat)
        af.addRow(self.h_note)
        af.addRow("Obukhov length L", self.ol)
        af.addRow("sigma_v", self.sigmav)
        af.addRow("u*", self.ustar)
        v.addWidget(atm)

        wind = QGroupBox("Wind direction")
        wf = QFormLayout(wind)
        self.use_wd = QCheckBox("Rotate into the wind direction")
        self.use_wd.setChecked(True)
        self.use_wd.setToolTip("Unticked, the map shows the footprint along the wind "
                               "(upwind distance and crosswind distance).")
        self.wind_dir = _spin(0, 360, 230, 0, 10, " deg", "Wind direction (from), 0-360.")
        self.use_wd.toggled.connect(self.wind_dir.setEnabled)
        wf.addRow(self.use_wd)
        wf.addRow("Direction", self.wind_dir)
        v.addWidget(wind)
        self._single_groups = (atm, wind)
        self._clim_groups = self._build_clim_groups(v)

        cont = QGroupBox("Source areas and grid")
        cf = QFormLayout(cont)
        self.rs = QLineEdit("10, 20, 30, 40, 50, 60, 70, 80")
        self.rs.setToolTip("Source areas of the contour lines in %, comma separated, "
                           "above 0 and at most 90.")
        self.source_area = QSpinBox()
        self.source_area.setRange(10, 90)
        self.source_area.setSingleStep(10)
        self.source_area.setValue(80)
        self.source_area.setSuffix(" %")
        self.source_area.setKeyboardTracking(False)
        self.source_area.setToolTip("Source area highlighted on the map and reported above "
                                    "it. Use one of the contour lines.")
        self.nx = QSpinBox()
        self.nx.setRange(600, 3000)  # 3000 takes about 3 s, 5000 took 9 s and 2.5 GB
        self.nx.setSingleStep(100)
        self.nx.setValue(1000)
        self.nx.setKeyboardTracking(False)
        self.nx.setToolTip("Number of grid elements of the footprint, at least 600. More "
                           "is finer and slower.")
        self.crop = QCheckBox("Crop grid to the largest contour")
        cf.addRow("Contours", self.rs)
        cf.addRow("Highlight", self.source_area)
        cf.addRow("Grid size", self.nx)
        cf.addRow(self.crop)
        v.addWidget(cont)
        self._grid_form = cf

        self.calc_btn = QPushButton("Calculate climatology")
        theme.set_button_role(self.calc_btn, "confirm")
        self.calc_btn.setToolTip("Calculate the footprint climatology of the selected "
                                 "records. A new click replaces a running calculation.")
        self.calc_btn.clicked.connect(self._calculate_clim)
        v.addWidget(self.calc_btn)

        disp = QGroupBox("Display")
        df = QFormLayout(disp)
        self.show_profile = QCheckBox("Profile and cumulative")
        self.show_profile.setChecked(True)
        self.show_rings = QCheckBox("Range rings")
        self.show_rings.setChecked(True)
        self.show_labels = QCheckBox("Contour labels")
        self.show_labels.setChecked(True)
        for w in (self.show_profile, self.show_rings, self.show_labels):
            df.addRow(w)
        v.addWidget(disp)

        cite = QLabel(f"Please cite: {_CITATION}")
        cite.setWordWrap(True)
        cite.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cite.setStyleSheet(f"color: {_C_MUTED}; font-size: 11px; padding-top: 6px;")
        v.addWidget(cite)
        v.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(host)
        scroll.setFixedWidth(330)
        return scroll

    def _build_varhost(self) -> QWidget:
        """Draggable variable list of the climatology mode (hidden in single mode)."""
        self._varhost = QWidget()
        lv = QVBoxLayout(self._varhost)
        lv.setContentsMargins(10, 6, 0, 6)
        lv.addWidget(list_header("Variable", "drag onto a column field"))
        self.varpanel = VariablePanel(draggable=True)
        self.varpanel.list.setToolTip("Drag a variable onto a column field of the "
                                      "climatology.")
        lv.addWidget(self.varpanel, stretch=1)
        self._varhost.setMinimumWidth(180)
        return self._varhost

    def _build_clim_groups(self, v: QVBoxLayout) -> tuple:
        """Input groups of the climatology mode, added to ``v``."""
        cols = QGroupBox("Data columns")
        cl = QVBoxLayout(cols)
        cl.setContentsMargins(6, 6, 6, 6)
        self.turb_cols = ColumnPicker(_TURB_SPECS, title="")
        self.turb_cols.setFlat(True)
        cl.addWidget(self.turb_cols)
        self.sigmav_var = QCheckBox("sigma_v is the variance")
        self.sigmav_var.setToolTip("The column is the variance of the lateral wind (EddyPro "
                                   "v_var). The model needs the standard deviation, so the "
                                   "square root of the column is taken.")
        cl.addWidget(self.sigmav_var)
        v.addWidget(cols)

        blh = QGroupBox("Boundary-layer height")
        bl = QVBoxLayout(blh)
        bl.setContentsMargins(6, 6, 6, 6)
        bf = QFormLayout()
        self.h_source = QComboBox()
        self.h_source.addItems([_H_CONSTANT, _H_COLUMN, _H_ESTIMATE])
        self.h_source.setToolTip(
            "Constant: one height for all records. Column: measured or modelled heights. "
            "Estimate from data: dv.flux.boundary_layer_height, after Appendix B of Kljun "
            "et al. (2015), from u*, L, the sensible heat flux and the air temperature.")
        self.clim_h = _spin(10.1, 10000, 1500, 0, 50, " m",
                            "Boundary-layer height of all records, above 10 m.")
        self.gamma = _spin(0.0001, 0.1, 0.01, 4, 0.001, " K m-1",
                           "Gradient of potential temperature above the boundary layer, "
                           "for the growth of the convective boundary layer. A smaller "
                           "value gives a higher boundary layer. 0.01 K m-1 is a typical "
                           "mid-latitude value.")
        bf.addRow("h from", self.h_source)
        bf.addRow("h", self.clim_h)
        self._h_form = bf
        bl.addLayout(bf)
        self.h_cols = ColumnPicker(_H_SPECS, title="")
        self.h_cols.setFlat(True)
        bl.addWidget(self.h_cols)
        gf = QFormLayout()
        gf.addRow("gamma", self.gamma)
        self._gamma_form = gf
        bl.addLayout(gf)
        self.add_h_btn = QPushButton("Add BLH to dataset")
        theme.set_button_role(self.add_h_btn, "confirm")
        self.add_h_btn.setToolTip("Add the estimated boundary-layer height of the date "
                                  "range as the column BLH.")
        self.add_h_btn.setEnabled(False)
        self.add_h_btn.clicked.connect(self._add_h)
        bl.addWidget(self.add_h_btn)
        v.addWidget(blh)

        rec = QGroupBox("Records")
        rf = QFormLayout(rec)
        self.date_start = QDateEdit()
        self.date_end = QDateEdit()
        for w in (self.date_start, self.date_end):
            w.setCalendarPopup(True)
            w.setDisplayFormat("yyyy-MM-dd")
        self.date_start.setToolTip("First day of the records, included.")
        self.date_end.setToolTip("Last day of the records, included.")
        self.records = QComboBox()
        self.records.addItems(list(_RECORDS))
        self.records.setToolTip(
            "Daytime and nighttime: potential radiation above 0 or not, from the site in "
            "Project settings. Unstable and stable: from the sign of L.")
        self.site_note = QLabel()
        self.site_note.setWordWrap(True)
        rf.addRow("From", self.date_start)
        rf.addRow("To", self.date_end)
        rf.addRow("Use", self.records)
        rf.addRow(self.site_note)
        v.addWidget(rec)

        dom = QGroupBox("Domain")
        df = QFormLayout(dom)
        self.domain_auto = QCheckBox(f"Half-width {FFP_DOMAIN_PER_ZM} x zm")
        self.domain_auto.setChecked(True)
        self.domain_auto.setToolTip("Size the domain from the measurement height. Untick "
                                    "to enter the half-width.")
        self.half_width = _spin(1, 100000, 1000, 0, 50, " m",
                                "Half-width of the square domain around the tower. It must "
                                "hold the largest contour line.")
        self.cells = QSpinBox()
        self.cells.setRange(100, 1000)
        self.cells.setSingleStep(50)
        self.cells.setValue(400)
        self.cells.setKeyboardTracking(False)
        self.cells.setToolTip("Number of cells along each side of the domain. The run "
                              "time grows with the square of it.")
        self.n_jobs = QSpinBox()
        self.n_jobs.setRange(0, os.cpu_count() or 1)
        self.n_jobs.setSpecialValueText("All cores")
        self.n_jobs.setToolTip("Number of worker processes. The result does not depend "
                               "on it.")
        df.addRow(self.domain_auto)
        df.addRow("Half-width", self.half_width)
        df.addRow("Cells per side", self.cells)
        df.addRow("Processes", self.n_jobs)
        v.addWidget(dom)
        return cols, blh, rec, dom

    def _apply_roughness_mode(self, *_) -> None:
        use_z0 = _ROUGHNESS[self.rough_combo.currentText()] == "z0"
        self._site_form.setRowVisible(self.z0, use_z0)
        # The climatology takes the wind speed from a column
        self._site_form.setRowVisible(self.umean, not use_z0 and not self._is_clim())
        self.rslayer.setEnabled(use_z0)
        self.turb_cols.set_visible_keys([s["key"] for s in _TURB_SPECS
                                         if s["key"] != "umean" or not use_z0])

    # --- climatology mode ----------------------------------------------
    def _is_clim(self) -> bool:
        return self.mode_combo.currentText() == _MODE_CLIM

    def _apply_mode(self) -> None:
        """Show the controls of the current mode."""
        clim = self._is_clim()
        for g in self._single_groups:
            g.setVisible(not clim)
        for g in self._clim_groups:
            g.setVisible(clim)
        self._varhost.setVisible(clim)
        self.calc_btn.setVisible(clim)
        self._grid_form.setRowVisible(self.nx, not clim)
        # The profile exists only for a single footprint
        self.show_profile.setEnabled(not clim)
        self._apply_roughness_mode()

    def _on_mode_changed(self, *_) -> None:
        self._apply_mode()
        if self._is_clim():
            self._runner.cancel()
            if self._clim is not None:
                self._plot = self._clim["plot"]
                self._new_plot()  # the highlight may have changed in single mode
                # The variable list just appeared and narrows the canvas, and the
                # status line may wrap to more lines, once the layout runs. Hero and
                # status now, the map after the layout, not at the old size (L480).
                self._show_clim_summary()
                self._clim_render_timer.start()
            elif self._clim_runner.is_busy:
                self._show_clim_message("Calculating the footprint climatology ...")
            else:
                self._show_clim_message("Pick the columns and press Calculate climatology.")
        else:
            self._clim_render_timer.stop()
            # The climatology plot is not the current one until the single result
            # lands: a display toggle meanwhile drew it in single mode (L470)
            self._plot = None
            # A running climatology goes on and is shown on the way back
            self._request()

    def _render_clim_after_layout(self) -> None:
        """Render the climatology of a switch to its mode, once the layout has settled."""
        if self._is_clim() and self._clim is not None:
            self._plot = self._clim["plot"]
            self._render_climatology()

    def _apply_h_source(self, *_) -> None:
        src = self.h_source.currentText()
        self._h_form.setRowVisible(self.clim_h, src == _H_CONSTANT)
        keys = {_H_COLUMN: ["h"], _H_ESTIMATE: ["heat_flux", "ta", "pa"]}.get(src, [])
        self.h_cols.set_visible_keys(keys)
        self.h_cols.setVisible(bool(keys))
        self._gamma_form.setRowVisible(self.gamma, src == _H_ESTIMATE)
        self.add_h_btn.setVisible(src == _H_ESTIMATE)

    def _apply_domain_auto(self, *_) -> None:
        auto = self.domain_auto.isChecked()
        self.half_width.setEnabled(not auto)
        if auto:
            self.half_width.setValue(math.ceil(FFP_DOMAIN_PER_ZM * self.zm.value()))

    def _show_site(self) -> None:
        """Site of Project settings, needed for the h estimate and day/night records."""
        if not Shiboken.isValid(self.site_note):  # the tab was closed
            return
        m = site.manager
        if m.configured:
            self.lat.setValue(m.latitude)  # the single-mode estimate starts there (L486)
            self.site_note.setText(
                f"Site (Project settings): {m.latitude:.4f} N, {m.longitude:.4f} E, "
                f"{format_utc_offset(m.utc_offset)}")
            self.site_note.setStyleSheet(f"QLabel {{ color: {_C_MUTED}; font-size: 11px; }}"
                                         + theme.manager.tooltip_qss())
        else:
            self.site_note.setText("No site in Project settings. The h estimate and the "
                                   "daytime and nighttime records need it.")
            self.site_note.setStyleSheet("QLabel { color: #C62828; font-size: 11px; }"
                                         + theme.manager.tooltip_qss())

    def _show_clim_message(self, message: str) -> None:
        self._plot = None
        self._set_hero(_CLIM_HERO_PLACEHOLDER)
        self.status.setText(message)
        self.canvas.show_message(message)

    def _mark_clim_stale(self, *_) -> None:
        if self._is_clim() and self._clim is not None and not self._clim_runner.is_busy:
            if self._clim_changed():
                self.status.setText("Settings changed. Press Calculate climatology to "
                                    "update the map.")
            elif self._plot is not None and self._plot.is_climatology:
                self._show_clim_summary()  # changed back

    def _clim_changed(self) -> bool:
        """True if the controls differ from the inputs of the shown climatology (L479)."""
        try:
            return self._clim_request() != self._clim["req"]
        except ValueError:
            return True

    def on_data_loaded(self, df, created: set | None = None) -> None:
        # Other records (another file, another date range): the estimated h of the
        # last run belongs to the old ones and is not added (L471). A new column, as
        # after Add BLH, keeps the records.
        new_records = self._df is not None and not df.index.equals(self._df.index)
        if new_records and self._clim is not None:
            self._clim["h"] = None
            self.add_h_btn.setEnabled(False)
            if self._is_clim():
                self.status.setText("The data changed. Press Calculate climatology to "
                                    "update the map.")
        self._df = df
        self.varpanel.set_variables(df.columns, created)
        guess = ffp_input_columns(df.columns)
        cols = [str(c) for c in df.columns]
        # A "(none)" pick stays unless its guess is a new column (e.g. after Add BLH)
        prev, self._seed_cols = self._seed_cols, set(cols)
        for picker in (self.turb_cols, self.h_cols):
            old = picker.picks()
            picker.seed(cols)
            for key, combo in picker.combos().items():
                if old.get(key) in cols or (old.get(key) == NONE_ITEM and prev is not None
                                            and guess.get(key) in prev | {""}):
                    combo.blockSignals(True)
                    combo.setCurrentText(old[key])  # seed may have guessed over "(none)"
                    combo.blockSignals(False)
                    continue  # the user's pick is still there
                combo.blockSignals(True)
                combo.setCurrentText(guess.get(key) or NONE_ITEM)
                combo.blockSignals(False)
                if key == "sigmav":
                    self.sigmav_var.setChecked(guess["sigmav_is_variance"])
            picker.refresh_availability()
        # A dataset with other days gets its full range
        days = None
        if isinstance(df.index, pd.DatetimeIndex) and len(df.index):
            days = (df.index.min().date(), df.index.max().date())
        # Without timestamps the run uses all records (L486)
        for w in (self.date_start, self.date_end):
            w.setEnabled(days is not None)
        if days != self._data_range:
            self._data_range = days
            for w in (self.date_start, self.date_end):
                w.blockSignals(True)
                if days is not None:
                    w.setDateRange(QDate(days[0]), QDate(days[1]))
                w.blockSignals(False)
            if days is not None:
                self.date_start.setDate(QDate(days[0]))
                self.date_end.setDate(QDate(days[1]))
        if self._is_clim() and self._clim is None:
            self._show_clim_message("Pick the columns and press Calculate climatology.")

    def _clim_request(self) -> dict:
        """Inputs of the climatology as keyword arguments of ``ffp_climatology_from_data``
        and ``ffp_climatology_to_code``.

        Raises:
            ValueError: If no data is loaded, a column is missing, the contours are
                invalid or the site is needed but not set.
        """
        if self._df is None:
            raise ValueError("Load a dataset first.")
        cols = {str(c) for c in self._df.columns}
        use_z0 = _ROUGHNESS[self.rough_combo.currentText()] == "z0"
        turb = self.turb_cols.picks()
        need = [("ustar", "u*"), ("ol", "Obukhov length"), ("sigmav", "sigma_v"),
                ("wind_dir", "wind direction")]
        if not use_z0:
            need.append(("umean", "wind speed"))
        hp = self.h_cols.picks()
        src = self.h_source.currentText()
        if src == _H_COLUMN:
            need_h = [("h", "boundary-layer height")]
        elif src == _H_ESTIMATE:
            need_h = [("heat_flux", "sensible heat flux"), ("ta", "air temperature")]
        else:
            need_h = []
        for picks, items in ((turb, need), (hp, need_h)):
            for key, label in items:
                if picks[key] not in cols:
                    raise ValueError(f"Pick a column for the {label}.")
        rs = self._contours()
        records = _RECORDS[self.records.currentText()]
        blh = None
        if src == _H_ESTIMATE:
            blh = dict(heat_flux=hp["heat_flux"], ta=hp["ta"],
                       pa=hp["pa"] if hp["pa"] in cols else None, gamma=self.gamma.value())
        req = dict(zm=self.zm.value(), ustar=turb["ustar"], ol=turb["ol"],
                   sigmav=turb["sigmav"], wind_dir=turb["wind_dir"],
                   umean=None if use_z0 else turb["umean"],
                   z0=self.z0.value() if use_z0 else None,
                   sigmav_is_variance=self.sigmav_var.isChecked(),
                   h=hp["h"] if src == _H_COLUMN else (
                       self.clim_h.value() if src == _H_CONSTANT else None),
                   blh=blh, records=records, rs=rs,
                   rslayer=self.rslayer.isChecked() and use_z0, crop=self.crop.isChecked(),
                   n_jobs=self.n_jobs.value() or -1)
        if blh is not None or records in ("daytime", "nighttime"):
            if not site.manager.configured:
                raise ValueError("The h estimate and the daytime and nighttime records "
                                 "need the site. Set latitude, longitude and UTC offset in "
                                 "Settings > Project settings.")
            req.update(lat=site.manager.latitude, lon=site.manager.longitude,
                       utc_offset=project_utc_offset())
        start = self.date_start.date().toString("yyyy-MM-dd")
        end = self.date_end.date().toString("yyyy-MM-dd")
        if self._data_range is not None:  # else no timestamps, all records
            if start > end:
                raise ValueError("The first day is after the last day.")
            # The full range of the data needs no selection
            req["start"] = None if start <= str(self._data_range[0]) else start
            req["end"] = None if end >= str(self._data_range[1]) else end
        hw = self.half_width.value()
        req.update(domain=[-hw, hw, -hw, hw], nx=self.cells.value())
        return req

    def _calculate_clim(self) -> None:
        try:
            req = self._clim_request()
        except ValueError as exc:
            self._clim_runner.cancel()
            self._on_clim_failed(str(exc))
            return
        used = [req[k] for k in ("ustar", "ol", "sigmav", "wind_dir", "umean") if req[k]]
        if isinstance(req["h"], str):
            used.append(req["h"])
        if req["blh"]:
            used += [c for c in (req["blh"]["heat_flux"], req["blh"]["ta"], req["blh"]["pa"])
                     if c]
        # Only the needed columns go to the worker
        data = self._df[list(dict.fromkeys(used))].copy()
        self.add_h_btn.setEnabled(False)
        self.status.setText("Calculating the footprint climatology ...")
        self._clim_runner.submit(self._compute_clim_payload, data, req,
                                 self.source_area.value())

    @staticmethod
    def _compute_clim_payload(data: pd.DataFrame, req: dict, source_area: int):
        """Climatology, its plot object and the record counts (pure, worker thread).

        ``ffp_climatology_from_data`` runs the workflow, the same call as the snippet
        of ``ffp_climatology_to_code`` (L488). Returns the message of a
        ``ValueError`` (input outside the model or no records) instead of the result.
        """
        from diive.core.plotting.footprint import FootprintPlot
        from diive.flux.lowres.footprint import ffp_climatology_from_data
        try:
            res = ffp_climatology_from_data(data, **req, verbose=0)
            plot = FootprintPlot(res.climatology, source_area=source_area / 100.)
        except ValueError as exc:
            return str(exc)
        return dict(plot=plot, n_in=res.n_records, h=res.blh, req=req)

    def _on_clim_failed(self, message: str) -> None:
        self._clim = None
        self.add_h_btn.setEnabled(False)
        if self._is_clim():
            self._show_clim_message(f"No footprint climatology: {message}")

    def _on_clim_done(self, payload) -> None:
        if isinstance(payload, str):
            self._on_clim_failed(payload)
            return
        self._clim = payload
        self.add_h_btn.setEnabled(payload["h"] is not None)
        if not self._is_clim():
            return
        self._plot = payload["plot"]
        self._rehighlight()  # the highlight may have changed during the run
        # Changes made during the run are not in this result (L479)
        if self._clim_changed():
            self.status.setText("Settings changed during the calculation. Press Calculate "
                                "climatology to update the map.")

    @property
    def climatology(self):
        """``FFPClimatology`` of the last climatology run, None without one."""
        return None if self._clim is None else self._clim["plot"].result

    def _render_climatology(self) -> None:
        """Hero, status and map of a climatology (no profile panels)."""
        if self._clim is None:  # the run failed since this plot was made (L470)
            return
        self._show_clim_summary()
        fig = self.canvas.fig
        for ax in list(fig.axes):
            fig.delaxes(ax)
        self.canvas.reset_layout()
        ax = fig.add_subplot()
        self._plot.plot(ax=ax, show_rings=self.show_rings.isChecked(),
                        show_contour_labels=self.show_labels.isChecked(), show_info=False)
        self.canvas.draw()
        self.canvas.reset_history()

    def _show_clim_summary(self) -> None:
        """Hero and status line of the climatology in ``self._plot``."""
        plot, clim = self._plot, self._clim
        self._clim["plot"] = plot  # keeps the highlight for a switch back
        n_in = clim["n_in"]
        metrics = [("FOOTPRINTS", f"{plot.n:,}", "Records in the climatology"),
                   ("SKIPPED", f"{n_in - plot.n:,}",
                    "Records with missing input or input outside the range of the model"),
                   ("PEAK", f"{plot.peak_distance:.0f} m",
                    "Distance of the maximum of the climatology from the tower")]
        if plot.source_area_distance is not None:
            metrics.append((f"{plot.source_area_r * 100:g} % CONTOUR",
                            f"{plot.source_area_distance:.0f} m",
                            "Largest distance of this source-area contour from the tower"))
        else:
            metrics.append(_CLIM_HERO_PLACEHOLDER[3])
        self._set_hero(metrics)
        text = f"{plot.n:,} of {n_in:,} records in the climatology"
        if n_in > plot.n:
            text += (f", {n_in - plot.n:,} skipped (missing input or outside the range of "
                     f"the model)")
        text += ". " + plot.info_text().split("   ·   ", 1)[-1].replace("   ·   ", ", ") + "."
        missing = [r for r, fr in zip(plot.result.rs or [], plot.result.fr or []) if fr is None]
        if missing:
            text += (" Contours " + ", ".join(f"{r * 100:g} %" for r in missing)
                     + " reach the edge of the domain or are too small for its cells and "
                       "are not drawn.")
        self.status.setText(text)

    def _add_h(self) -> None:
        """Add the estimated boundary-layer height of the last run as the column BLH."""
        if self._clim is None or self._clim["h"] is None:
            return
        req = self._clim["req"]
        out = pd.DataFrame({"BLH": self._clim["h"]})
        out.attrs[ATTRS_KEY] = {"BLH": provenance_attr(
            origin=DERIVED, parent=req["ustar"], operation="Boundary-layer height",
            params={"ustar": req["ustar"], "ol": req["ol"],
                    "heat_flux": req["blh"]["heat_flux"], "ta": req["blh"]["ta"],
                    "pa": str(req["blh"]["pa"]), "gamma": str(req["blh"]["gamma"]),
                    "lat": str(req["lat"]), "lon": str(req["lon"]),
                    "utc_offset": str(req["utc_offset"])},
            tags=["boundary_layer_height", "footprint"])}
        if not self._emit_features(out):
            return
        self.status.setText("Added BLH (boundary-layer height of the date range) to the "
                            "dataset.")
        self.add_h_btn.setEnabled(False)

    # --- state ---------------------------------------------------------
    def _state_controls(self) -> dict:
        return {"zm": self.zm, "roughness": self.rough_combo, "z0": self.z0,
                "umean": self.umean, "rslayer": self.rslayer, "h": self.h,
                "estimate_h": self.estimate_h, "lat": self.lat, "ol": self.ol,
                "sigmav": self.sigmav, "ustar": self.ustar, "use_wd": self.use_wd,
                "wind_dir": self.wind_dir, "rs": self.rs, "source_area": self.source_area,
                "nx": self.nx, "crop": self.crop, "show_profile": self.show_profile,
                "show_rings": self.show_rings, "show_labels": self.show_labels}

    def _clim_controls(self) -> dict:
        """Controls of the climatology mode (the dates are saved apart)."""
        controls = {f"col_{k}": c for k, c in self.turb_cols.combos().items()}
        controls.update({f"col_{k}": c for k, c in self.h_cols.combos().items()})
        controls.update({"sigmav_var": self.sigmav_var, "h_source": self.h_source,
                         "clim_h": self.clim_h, "gamma": self.gamma, "records": self.records,
                         "domain_auto": self.domain_auto, "half_width": self.half_width,
                         "cells": self.cells, "n_jobs": self.n_jobs})
        return controls

    def save_state(self) -> dict:
        from diive.gui.widgets.state_utils import save_controls
        controls = save_controls(self._state_controls())
        if self._h_entered is not None:  # the box shows the estimate (L486)
            controls["h"] = self._h_entered
        return {"controls": controls,
                "mode": self.mode_combo.currentText(),
                "clim": save_controls(self._clim_controls()),
                "dates": [self.date_start.date().toString("yyyy-MM-dd"),
                          self.date_end.date().toString("yyyy-MM-dd")]}

    def restore_state(self, state: dict) -> None:
        from diive.gui.widgets.state_utils import restore_controls, unrestored_message
        unrestored = restore_controls(self._state_controls(), state.get("controls"))
        self.wind_dir.setEnabled(self.use_wd.isChecked())
        self.lat.setEnabled(self.estimate_h.isChecked())
        unrestored += restore_controls(self._clim_controls(), state.get("clim"))
        for picker in (self.turb_cols, self.h_cols):
            picker.refresh_availability()
        dates = state.get("dates")
        if dates and self._data_range is not None:  # outside the data: clamped
            self.date_start.setDate(QDate.fromString(dates[0], "yyyy-MM-dd"))
            self.date_end.setDate(QDate.fromString(dates[1], "yyyy-MM-dd"))
        self._apply_h_source()
        self._apply_domain_auto()
        if state.get("mode") in (_MODE_SINGLE, _MODE_CLIM):
            self.mode_combo.setCurrentText(state["mode"])  # shows the mode's controls
        self._apply_roughness_mode()
        self._request()
        if unrestored:  # e.g. a saved column that is not in the data (L486)
            labels = {f"col_{s['key']}": s["label"] for s in _TURB_SPECS + _H_SPECS}
            self.status.setText(unrestored_message(unrestored, labels))

    # --- boundary-layer height estimate -------------------------------
    def _estimated_h(self) -> tuple[float | None, str]:
        """Estimated h and the note for the user, or None where h stays as entered."""
        if not self.estimate_h.isChecked():
            return None, ""
        ol, lat = self.ol.value(), self.lat.value()
        if ol < 0:
            return None, ("Unstable (L < 0): the convective boundary layer grows during "
                          "the day with the heat flux (Kljun et al. 2015, Eq. B5), so one "
                          "record cannot give its height. Enter h. For time series, "
                          "dv.flux.boundary_layer_height estimates it.")
        if ol == 0:
            return None, ""
        if lat == 0:
            return None, ("At latitude 0 the Coriolis parameter is 0 and the formula has "
                          "no solution. Enter h.")
        # Imported here: diive.flux is not needed until the box is ticked
        from diive.flux.lowres.boundarylayer import blh_stable, coriolis_parameter
        h = float(blh_stable(self.ustar.value(), ol, coriolis_parameter(lat)))
        note = f"Stable (L > 0): h = {h:.0f} m after Nieuwstadt (1981), Eq. B1 of Kljun et al. (2015)."
        if h <= 10:
            note += " The footprint model needs h above 10 m."
        return h, note

    def _apply_h_estimate(self) -> None:
        """Show the estimate in the h box (locked) and the note below it."""
        h, note = self._estimated_h()
        self.h.setEnabled(h is None)
        if h is not None:
            if self._h_entered is None:
                self._h_entered = self.h.value()
            self.h.blockSignals(True)  # the estimate follows the inputs, no extra run
            self.h.setValue(h)
            self.h.blockSignals(False)
            self._h_estimate_shown = self.h.value()
        elif self._h_entered is not None:
            # Back to the entered h, unless the box was set since (L486)
            if self.h.value() == self._h_estimate_shown:
                self.h.blockSignals(True)
                self.h.setValue(self._h_entered)
                self.h.blockSignals(False)
            self._h_entered = self._h_estimate_shown = None
        self.h_note.setText(note)
        self.h_note.setVisible(bool(note))

    # --- run -----------------------------------------------------------
    def _params(self) -> dict:
        """Model inputs as ``ffp_footprint`` keyword arguments.

        Raises:
            ValueError: If the contour list is not a list of numbers above 0 and at
                most 90 (%).
        """
        use_z0 = _ROUGHNESS[self.rough_combo.currentText()] == "z0"
        rs = self._contours()
        # The estimate, not the h box: the box clamps values below 10.1 m
        h = self._estimated_h()[0]
        return dict(zm=self.zm.value(), h=self.h.value() if h is None else h, ol=self.ol.value(),
                    sigmav=self.sigmav.value(), ustar=self.ustar.value(),
                    z0=self.z0.value() if use_z0 else None,
                    umean=None if use_z0 else self.umean.value(),
                    wind_dir=self.wind_dir.value() if self.use_wd.isChecked() else None,
                    rs=rs, rslayer=self.rslayer.isChecked() and use_z0,
                    nx=self.nx.value(), crop=self.crop.isChecked())

    def _contours(self) -> list | None:
        """Source areas of the contour lines as fractions, None for no contours.

        Raises:
            ValueError: If the contour list is not a list of numbers above 0 and at
                most 90 (%).
        """
        text = self.rs.text().replace(";", ",")
        try:
            rs = [float(t) for t in text.split(",") if t.strip()]
        except ValueError:
            raise ValueError("Contours must be numbers in %, comma separated.") from None
        if any(not 0 < r <= 90 for r in rs):
            raise ValueError("Contours must be above 0 and at most 90 %.")
        return [r / 100. for r in rs] or None

    def _request(self) -> None:
        if self._is_clim():  # the climatology runs only on Calculate
            self._mark_clim_stale()
            return
        self._apply_h_estimate()
        try:
            params = self._params()
        except ValueError as exc:
            # A run for the previous values would otherwise land and draw over the
            # message (L446)
            self._runner.cancel()
            self._on_failed(str(exc))
            return
        self.status.setText("Calculating the footprint ...")
        self._runner.submit(self._compute_payload, params, self.source_area.value())

    @staticmethod
    def _compute_payload(params: dict, source_area: int):
        """Footprint, its plot object and the inputs (pure, runs on the worker thread)."""
        from diive.core.plotting.footprint import FootprintPlot
        from diive.flux.lowres.footprint import ffp_footprint
        try:
            fp = ffp_footprint(**params, verbose=0)
            plot = FootprintPlot(fp, source_area=source_area / 100.)
        except ValueError as exc:  # input outside the model's range: a message, not a crash
            return str(exc), params, source_area
        return plot, params, source_area

    def _set_hero(self, metrics) -> None:
        """Show ``metrics`` in the hero band, rebuilt only when they changed.

        The band always holds metric slots (placeholders without a result), so its
        height stays the same. A band that grew with the first result shrank the
        canvas after the draw and rendered the figure twice more (L455).
        """
        if metrics != self._hero_metrics:
            self.hero.set_metrics(metrics)
            self._hero_metrics = metrics

    def _on_failed(self, message: str) -> None:
        self._plot = None
        self._set_hero(_HERO_PLACEHOLDER)
        self.status.setText(f"No footprint: {message}")
        self.canvas.show_message("No footprint for these values.\n" + message)

    def _on_done(self, payload) -> None:
        plot, params, area = payload
        if isinstance(plot, str):
            self._on_failed(plot)
            return
        self._plot, self._plot_params, self._plot_area = plot, params, area
        if area != self.source_area.value():  # the highlight changed during the run
            self._rehighlight()
            return
        self._render()

    def _redraw(self, *_) -> None:
        if self._plot is not None:
            self._render()

    def _rehighlight(self, *_) -> None:
        """Report and highlight another source area without rerunning the model."""
        if self._plot is None:
            return
        self._new_plot()
        self._render()

    def _new_plot(self) -> None:
        """Plot object of the current result for the current highlight."""
        from diive.core.plotting.footprint import FootprintPlot
        self._plot_area = self.source_area.value()
        self._plot = FootprintPlot(self._plot.result, source_area=self._plot_area / 100.)

    def _render(self) -> None:
        if self._plot.is_climatology:
            self._render_climatology()
            return
        plot, p = self._plot, self._plot_params
        metrics = [("PEAK", f"{plot.peak_distance:.0f} m",
                    "Distance of the footprint peak from the tower")]
        if plot.source_area_distance is not None:
            metrics.append((f"{plot.source_area_r * 100:g} % CONTOUR",
                            f"{plot.source_area_distance:.0f} m",
                            "Largest distance of this source-area contour from the tower"))
        if plot.cumulative_distance is not None:
            metrics.append((f"{self._plot_area} % ALONG WIND",
                            f"{plot.cumulative_distance:.0f} m",
                            "Upwind distance within which the crosswind-integrated "
                            "footprint reaches this source area"))
        metrics.append(("zm / L", f"{p['zm'] / p['ol']:.3g}",
                        "Stability parameter: negative unstable, positive stable"))
        self._set_hero(metrics)
        missing = [r for r, fr in zip(plot.result.rs or [], plot.result.fr or []) if fr is None]
        note = ""
        if missing:
            note = (" Contours " + ", ".join(f"{r * 100:g} %" for r in missing)
                    + " reach the edge of the grid and are not drawn.")
        self.status.setText(plot.info_text().replace("   ·   ", ", ") + "." + note)

        fig = self.canvas.fig
        # Figure.clear() in reset_layout clears every old panel before removing it.
        # Removed axes need no clearing.
        for ax in list(fig.axes):
            fig.delaxes(ax)
        self.canvas.reset_layout()
        with_profile = self.show_profile.isChecked()
        self._map_on_top = with_profile and self._map_on_top_fits()
        if self._map_on_top:
            gs = fig.add_gridspec(2, 2, height_ratios=(2, 1))
            ax = fig.add_subplot(gs[0, :])
            ax_prof = fig.add_subplot(gs[1, 0])
            ax_cum = fig.add_subplot(gs[1, 1], sharex=ax_prof)
        elif with_profile:
            # The map is square, so its width sets its size; the profile panels do
            # with less
            gs = fig.add_gridspec(2, 2, width_ratios=(2, 1))
            ax = fig.add_subplot(gs[:, 0])
            ax_prof = fig.add_subplot(gs[0, 1])
            ax_cum = fig.add_subplot(gs[1, 1], sharex=ax_prof)
        else:
            ax = fig.add_subplot()
        # No subtitle: the status line above shows the same numbers, and the subtitle,
        # wider than the map in a narrow window, made constrained layout shrink the map
        plot.plot(ax=ax, show_rings=self.show_rings.isChecked(),
                  show_contour_labels=self.show_labels.isChecked(), show_info=False)
        if with_profile:
            plot.plot_profile(ax_profile=ax_prof, ax_cumulative=ax_cum)
            # Constrained layout counts only the middle of an x label, so the long label
            # of the narrow profile column ran past the canvas edge. Right-aligned it
            # extends into the free space on the left.
            ax_cum.set_xlabel(ax_cum.get_xlabel(), loc="right")
            if self._map_on_top:  # side by side, the profile needs its own distances
                ax_prof.tick_params(labelbottom=True)
        self.canvas.draw()
        self.canvas.reset_history()

    def _map_on_top_fits(self) -> bool:
        """True when the canvas is too narrow for the profile panels beside the map.

        Beside the map the square map gets two thirds of the width. On a canvas
        about as tall as wide or taller, the map is larger above the profile panels.
        """
        w, h = self.canvas.fig.bbox.size
        return w < 1.15 * h

    def _on_canvas_resize(self, _event) -> None:
        if (self._plot is not None and self.show_profile.isChecked() and not self._is_clim()
                and self._map_on_top_fits() != self._map_on_top):
            self._arrange_timer.start()  # once the size settles

    def _rearrange(self) -> None:
        """Render again when a resize changed which arrangement fits."""
        if (self._plot is not None and self.show_profile.isChecked() and not self._is_clim()
                and self._map_on_top_fits() != self._map_on_top):
            self._render()

    # --- codegen -------------------------------------------------------
    def _python_code(self) -> str | None:
        if self._is_clim():
            try:
                req = self._clim_request()
            except ValueError:
                return None
            return ffp_climatology_to_code(**req, source_area=self.source_area.value() / 100.)
        try:
            p = self._params()
        except ValueError:
            return None
        return ffp_footprint_to_code(**p, source_area=self.source_area.value() / 100.)
