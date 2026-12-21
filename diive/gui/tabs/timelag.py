"""
GUI.TABS.TIMELAG: TIME-LAG ANALYSIS (EC concentration ↔ wind pairing)
=====================================================================

"What is the optimal time lag for each gas?" Eddy-covariance gas analysers sit
downstream of the sonic anemometer, so a gas signal arrives a fraction of a
second after the wind. This tab analyses the distribution of measured lags (any
column holding a time lag in seconds, one value per averaging period), detects
the peak lag and its range (where the smoothed histogram stands above its
background), and formats an
EddyPro-ready search window. Lag columns of the EddyPro FLUXNET output
(`*_TLAG_ACTUAL`) are listed first and preselected.

All computation + plotting is the library's `dv.flux.TimeLagAnalysis`; this tab
only collects parameters, picks the lag column, and embeds the 4-panel figure in
its canvas (strict GUI<->library separation). The **Load example TLAG data**
button loads the bundled lag dataset (`load_exampledata_parquet_tlag_vars_level0`)
locally so the feature is usable even when the active dataset has no lag column.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import diive as dv
from diive.gui import theme
from diive.gui.tabs.base import DiiveTab
from diive.gui.widgets.mpl_canvas import MplCanvas
from diive.gui.widgets.tab_chrome import build_titlebar

#: Suffix of the found-lag columns in the EddyPro FLUXNET output (CO2_TLAG_ACTUAL).
_TLAG_SUFFIX = "_TLAG_ACTUAL"

_LAG_TOOLTIP = (
    "Column holding the time lag in seconds, one value per averaging period "
    "(the lag found by covariance maximisation). Any column name works. "
    "Lag columns of the EddyPro FLUXNET output (*_TLAG_ACTUAL, e.g. "
    "CO2_TLAG_ACTUAL) are listed first and preselected.")

_EXPLANATION = (
    "<b>Time-lag analysis.</b> A gas analyser is downstream of the sonic "
    "anemometer, so each gas signal lags the wind by a fraction of a second. "
    "This view builds a histogram of the measured lags for a gas, marks the "
    "<b>peak</b> lag (black), the <b>detected range</b> around it (teal), an "
    "<b>EddyPro</b>-ready search window expanded by one 0.05&nbsp;s step (orange), "
    "and your <b>reference</b> acceptable window (purple). Use the EddyPro range as "
    "the covariance-maximisation search window for that gas."
)


class TimeLagAnalysisTab(DiiveTab):
    """Time-lag distribution analysis for EC gas channels."""

    title = "Time lag"

    def build(self) -> QWidget:
        self._df = None          # active dataset (app-pushed or example)
        self._shown = None       # (column, series) of the result on screen

        root = QWidget()
        root_lay = QVBoxLayout(root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)
        root_lay.addLayout(build_titlebar(self.title))  # shared tab header
        body = QWidget()
        row = QHBoxLayout(body)

        # Left: fixed-width, scrollable config column.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        inner = QWidget()
        col = QVBoxLayout(inner)
        col.addWidget(self._build_explanation())
        col.addWidget(self._lag_group())
        col.addWidget(self._params_group())
        self.run_btn = QPushButton("Analyze && plot")
        self.run_btn.clicked.connect(self._analyze)
        col.addWidget(self.run_btn)
        self.example_btn = QPushButton("Load example TLAG data")
        self.example_btn.clicked.connect(self._load_example)
        col.addWidget(self.example_btn)
        col.addStretch(1)
        scroll.setWidget(inner)
        row.addWidget(scroll)

        # Right: embedded figure + results readout.
        right = QVBoxLayout()
        self.canvas = MplCanvas()
        # plot_gas() lays out its own 4-panel gridspec with explicit margins;
        # keep the canvas from re-flowing it (like the ridgeline tab).
        self.canvas.auto_layout = False
        self.canvas.fig.set_layout_engine("none")
        right.addWidget(self.canvas, stretch=1)
        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setMaximumHeight(120)
        right.addWidget(self.results)
        row.addLayout(right, stretch=1)

        root_lay.addWidget(body, stretch=1)
        self._update_availability()
        return root

    # --- sub-widgets ---------------------------------------------------
    def _build_explanation(self) -> QWidget:
        lbl = QLabel(_EXPLANATION)
        lbl.setWordWrap(True)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        list_bg = theme.manager.tokens["LIST_BG"]
        border = theme.manager.tokens["BORDER"]
        lbl.setStyleSheet(
            f"QLabel {{ background: {list_bg}; border: 1px solid {border};"
            f" border-radius: 6px; padding: 8px 10px; color: #37474F; }}")
        return lbl

    def _lag_group(self) -> QGroupBox:
        box = QGroupBox("Data")
        form = QFormLayout(box)
        self.lag_col = QComboBox()
        self.lag_col.setPlaceholderText("Select the time lag column")
        self.lag_col.setToolTip(_LAG_TOOLTIP)
        self.lag_col.currentIndexChanged.connect(self._update_availability)
        label = QLabel("Time lag (s)")
        label.setToolTip(_LAG_TOOLTIP)
        form.addRow(label, self.lag_col)
        return box

    def _params_group(self) -> QGroupBox:
        box = QGroupBox("Parameters")
        form = QFormLayout(box)

        self.fringe_low = self._spin(5, 0, 100)
        self.fringe_low.setToolTip(
            "Lower fringe bin to exclude (edge bins accumulate non-physical lags).")
        self.fringe_high = self._spin(10, 0, 100)
        self.fringe_high.setToolTip("Upper fringe bin to exclude.")
        fringe = QHBoxLayout()
        fringe.setContentsMargins(0, 0, 0, 0)
        fringe.addWidget(self.fringe_low)
        fringe.addWidget(self.fringe_high)
        fringe_w = QWidget()
        fringe_w.setLayout(fringe)
        form.addRow("Ignore fringe bins", fringe_w)

        self.lag_window_min = self._dspin(0.05, -10, 10, 2, 0.05)
        self.lag_window_min.setToolTip("Lower bound of the reference acceptable lag window (s).")
        form.addRow("Window min (s)", self.lag_window_min)
        self.lag_window_max = self._dspin(1.00, -10, 10, 2, 0.05)
        self.lag_window_max.setToolTip("Upper bound of the reference acceptable lag window (s).")
        form.addRow("Window max (s)", self.lag_window_max)

        self.hist_start = self._dspin(0.0, -100, 100, 2, 0.05)
        self.hist_start.setToolTip("Lowest lag kept for display/analysis (s).")
        form.addRow("Histogram start (s)", self.hist_start)
        self.hist_end = self._dspin(10.0, -100, 100, 2, 0.05)
        self.hist_end.setToolTip("Highest lag kept for display/analysis (s).")
        form.addRow("Histogram end (s)", self.hist_end)

        self.peak_fraction = self._dspin(0.10, 0.0, 0.95, 2, 0.05)
        self.peak_fraction.setToolTip(
            "Where the peak range ends: share of the peak height above the background "
            "of the histogram. Lower = wider range.")
        form.addRow("Peak range share", self.peak_fraction)
        self.smooth_seconds = self._dspin(0.25, 0.0, 5.0, 2, 0.05)
        self.smooth_seconds.setToolTip(
            "Width of the moving mean over the histogram before the peak range is found (s).")
        form.addRow("Smoothing (s)", self.smooth_seconds)

        self.zoom_before = self._dspin(0.5, 0.0, 10.0, 2, 0.1)
        self.zoom_before.setToolTip("Zoom offset before the peak (s).")
        self.zoom_after = self._dspin(0.8, 0.0, 10.0, 2, 0.1)
        self.zoom_after.setToolTip("Zoom offset after the peak (s).")
        zoom = QHBoxLayout()
        zoom.setContentsMargins(0, 0, 0, 0)
        zoom.addWidget(self.zoom_before)
        zoom.addWidget(self.zoom_after)
        zoom_w = QWidget()
        zoom_w.setLayout(zoom)
        form.addRow("Zoom margin (s)", zoom_w)
        return box

    @staticmethod
    def _spin(value, lo, hi) -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(lo, hi)
        sp.setValue(value)
        return sp

    @staticmethod
    def _dspin(value, lo, hi, decimals, step) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setValue(value)
        return sp

    # --- data flow -----------------------------------------------------
    @staticmethod
    def _lag_candidates(df) -> list[str]:
        """Numeric columns, EddyPro FLUXNET lag columns (*_TLAG_ACTUAL) first."""
        numeric = [c for c in df.columns
                   if pd.api.types.is_numeric_dtype(df[c])
                   and not pd.api.types.is_bool_dtype(df[c])]
        eddypro = [c for c in numeric if str(c).endswith(_TLAG_SUFFIX)]
        return eddypro + [c for c in numeric if c not in eddypro]

    def on_data_loaded(self, df, created: set | None = None) -> None:
        self._df = df
        self._refresh_columns()
        # Keep a shown result only while it still matches the selected data.
        col = self._selected_column()
        if self._shown is not None and (
                col is None or col != self._shown[0]
                or not self._df[col].equals(self._shown[1])):
            self._clear_result()
        self._update_availability()

    def _refresh_columns(self) -> None:
        cols = self._lag_candidates(self._df) if self._df is not None else []
        names = [str(c) for c in cols]
        current = self.lag_col.currentText()
        self.lag_col.blockSignals(True)
        self.lag_col.clear()
        self.lag_col.addItems(names)
        if current and current in names:
            self.lag_col.setCurrentText(current)
        elif names and names[0].endswith(_TLAG_SUFFIX):
            self.lag_col.setCurrentIndex(0)
        else:
            # No EddyPro lag column: the user has to pick the lag column.
            self.lag_col.setCurrentIndex(-1)
        self.lag_col.blockSignals(False)

    def _selected_column(self):
        """The dataset's own label of the selected column, or None."""
        i = self.lag_col.currentIndex()
        if i < 0 or self._df is None:
            return None
        return self._lag_candidates(self._df)[i]

    def _clear_result(self) -> None:
        """Remove a figure and readout that no longer match the selection."""
        self._shown = None
        self.canvas.fig.clear()
        self.canvas.draw()

    def _update_availability(self) -> None:
        col = self._selected_column()
        if self._shown is not None and col != self._shown[0]:
            self._clear_result()
        self.run_btn.setEnabled(col is not None)
        if self._shown is not None:
            return  # the readout of the shown result stays
        if self.lag_col.count() == 0:
            self.results.setPlainText(
                "No numeric columns in the active dataset.\n"
                "Click 'Load example TLAG data' to explore the feature.")
        elif col is None:
            self.results.setPlainText(
                "No EddyPro time lag column (*_TLAG_ACTUAL) found.\n"
                "Select the column holding the time lag in seconds, or click "
                "'Load example TLAG data' to explore the feature.")
        else:
            self.results.setPlainText(
                f"Time lag column: {col}\nClick 'Analyze & plot' to run.")

    def _load_example(self) -> None:
        try:
            from diive.configs.exampledata import (
                load_exampledata_parquet_tlag_vars_level0,
            )
            self._df = load_exampledata_parquet_tlag_vars_level0()
        except Exception as err:
            self.results.setPlainText(f"Could not load example data:\n{err}")
            return
        self._refresh_columns()
        self._clear_result()
        self._update_availability()
        if self.lag_col.currentIndex() >= 0:
            self._analyze()

    # --- analysis (library work) ---------------------------------------
    def _analyze(self) -> None:
        col = self._selected_column()
        if col is None:
            return
        try:
            # Fresh instance each run so parameter edits aren't masked by its cache.
            analysis = dv.flux.TimeLagAnalysis(
                df=self._df,
                ignore_fringe_bins=[self.fringe_low.value(), self.fringe_high.value()],
                lag_window_min=self.lag_window_min.value(),
                lag_window_max=self.lag_window_max.value(),
                histogram_start_seconds=self.hist_start.value(),
                histogram_end_seconds=self.hist_end.value(),
                peak_fraction=self.peak_fraction.value(),
                smooth_seconds=self.smooth_seconds.value(),
                zoom_margin=[self.zoom_before.value(), self.zoom_after.value()],
            )
            res = analysis.analyze_gas(column=col)
            self.canvas.fig.set_layout_engine("none")
            analysis.plot_gas(column=col, fig=self.canvas.fig, show=False)
        except Exception as err:
            self._clear_result()
            self.results.setPlainText(f"Analysis failed for {col}:\n{err}")
            return
        self._shown = (col, res['series'])
        self.results.setPlainText(
            f"{col}  ·  {res['first_date']} – {res['last_date']}\n"
            f"Peak lag:       {res['peak']:.3f} s\n"
            f"Detected range: {res['peak_min']:.3f} – {res['peak_max']:.3f} s\n"
            f"EddyPro input:  {res['eddypro_min']:.3f} – {res['eddypro_max']:.3f} s")
        self.canvas.draw()

    # --- project save/restore ------------------------------------------
    def _controls(self) -> dict:
        # New key, not "gas": older projects saved a gas name ("CO2"), which in
        # EddyPro data would now select the concentration column of that name.
        return {"lag_col": self.lag_col, "fringe_low": self.fringe_low,
                "fringe_high": self.fringe_high,
                "lag_window_min": self.lag_window_min,
                "lag_window_max": self.lag_window_max,
                "hist_start": self.hist_start,
                "hist_end": self.hist_end,
                "peak_fraction": self.peak_fraction,
                "smooth_seconds": self.smooth_seconds,
                "zoom_before": self.zoom_before, "zoom_after": self.zoom_after}

    def save_state(self) -> dict:
        from diive.gui.widgets.state_utils import save_controls
        return {"controls": save_controls(self._controls())}

    def restore_state(self, state: dict) -> None:
        from diive.gui.widgets.state_utils import restore_controls
        restore_controls(self._controls(), state.get("controls") or {})
