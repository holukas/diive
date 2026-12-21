"""
PLOTTING: SHARED HELPER FUNCTIONS
=================================

Low-level helpers shared across the plotting classes: figure/axes setup, spine
and tick formatting, legends, grids, zero lines and a quick exploratory plot.

Part of the diive library: https://github.com/holukas/diive
"""
import contextlib
import time
from pathlib import Path
from typing import Literal

import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, _api, _pylab_helpers, dates as mdates
from matplotlib.collections import Collection, PolyCollection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from pandas import DataFrame, Series

import diive.core.plotting.styles.LightTheme as theme
from diive.core.times.times import current_datetime
from diive.core.utils.console import info


def decimate_line(x: np.ndarray, y: np.ndarray, xmin: float, xmax: float,
                  n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Thin a long line to the samples that decide how it looks on screen.

    The range ``[xmin, xmax]`` is cut into ``n_bins`` equal-width columns and
    each column keeps only its first, last, lowest and highest valid sample
    (the M4 rule of Jugel et al. 2014). With at least one column per pixel,
    a line drawn through those samples covers the same pixels as the full
    line, so spikes and extremes are never lost. Every returned value is a
    real sample. The nearest sample outside the range on each side is kept
    too, so the line runs on to the axes edge.

    Gaps survive: a NaN is inserted between two kept samples whenever the
    original record has a missing value between them, so the drawn line
    breaks where the full line breaks.

    Args:
        x: Sample positions, sorted ascending (e.g. date numbers).
        y: Sample values; NaN marks a missing record.
        xmin, xmax: Visible x-range.
        n_bins: Number of columns, e.g. the axes width in pixels.

    Returns:
        ``(x, y)`` arrays of the kept samples, in order. When the visible slice
        is already short (at most four samples per column) it is returned
        unthinned.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    lo = max(int(np.searchsorted(x, xmin, side='left')) - 1, 0)
    hi = min(int(np.searchsorted(x, xmax, side='right')) + 1, x.size)
    xs, ys = x[lo:hi], y[lo:hi]
    if n_bins < 1 or xmax <= xmin or xs.size <= 4 * n_bins:
        return xs, ys

    # Work on the valid samples only; `broken` marks a valid sample whose
    # predecessor in the record is missing, i.e. where the full line breaks.
    pos = np.flatnonzero(~np.isnan(ys))
    if pos.size == 0:
        return xs[:0], ys[:0]
    xv, yv = xs[pos], ys[pos]
    broken = np.r_[False, np.diff(pos) > 1]
    n = xv.size

    # Column of every sample. The two edge samples outside the range land in
    # columns -1 and n_bins of their own. x is sorted, so the columns are too.
    col = np.floor((xv - xmin) / (xmax - xmin) * n_bins)
    col = np.clip(col, -1, n_bins).astype(np.int64)
    # One group per unbroken stretch of line inside one column, so each
    # stretch keeps its own vertical extent.
    starts = np.flatnonzero(np.r_[True, (col[1:] != col[:-1]) | broken[1:]])
    ends = np.r_[starts[1:], n] - 1
    counts = ends - starts + 1

    idx = np.arange(n)
    group_min = np.repeat(np.minimum.reduceat(yv, starts), counts)
    group_max = np.repeat(np.maximum.reduceat(yv, starts), counts)
    at_min = np.minimum.reduceat(np.where(yv == group_min, idx, n), starts)
    at_max = np.minimum.reduceat(np.where(yv == group_max, idx, n), starts)
    keep = np.unique(np.concatenate([starts, ends, at_min, at_max]))

    xd, yd = xv[keep], yv[keep]
    # A break strictly after one kept sample and up to the next splits them.
    breaks_up_to = np.cumsum(broken)
    gap = breaks_up_to[keep[1:]] - breaks_up_to[keep[:-1]] > 0
    if gap.any():
        at = np.flatnonzero(gap) + 1
        xd = np.insert(xd, at, xd[at - 1])
        yd = np.insert(yd, at, np.nan)
    return xd, yd


def annotate_end_value(ax: plt.Axes, x, y, text: str, color: str,
                       size: float = 12, zorder: int = 99, pad_points: float = 6):
    """Annotate a series' end value *inside* the axes.

    The end point sits at the right data edge, so a right-aligned (rightward-
    growing) label spills past the right spine. The label is therefore anchored
    to the LEFT of the point; its vertical anchor flips to whichever side keeps
    it inside when the point sits near the top or bottom of the current y-range.

    Call this AFTER the axes y-limits are final (the placement reads them).
    """
    ylo, yhi = ax.get_ylim()
    span = yhi - ylo
    frac = (y - ylo) / span if span else 0.5
    if frac > 0.85:
        va, voff = 'top', -pad_points       # near the top -> text below the point
    elif frac < 0.15:
        va, voff = 'bottom', pad_points     # near the bottom -> text above
    else:
        va, voff = 'center', 0
    ax.annotate(text, xy=(x, y), xytext=(-pad_points, voff),
                textcoords='offset points', ha='right', va=va,
                size=size, color=color, zorder=zorder)


# TODO generalize for other classes
def set_fig(ax: plt.Axes):
    """Return ``(fig, ax, showplot)``: reuse a given *ax*, or create a new figure if None."""
    if ax:
        # If ax is given, plot directly to ax, no fig needed
        fig = None
        # self.ax = self.ax
        showplot = False
    else:
        # If no ax is given, create fig and ax and then show the plot
        fig, ax = create_ax()
        showplot = True
    return fig, ax, showplot





def make_patch_spines_invisible(ax):
    """Keep the frame on but hide the axes background patch and all spines."""
    ax.set_frame_on(True)
    ax.patch.set_visible(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def show_ticks_on_all_spines(ax, left=True, right=True, top=True, bottom=True):
    """Enable tick marks on the selected spines."""
    ax.tick_params(left=left, right=right, top=top, bottom=bottom)


def hide_ticks_and_ticklabels(ax):
    """Hide all tick marks and tick labels on *ax*."""
    ax.tick_params(left=False, right=False, top=False, bottom=False,
                   labelleft=False, labelright=False, labeltop=False, labelbottom=False)


def hide_xaxis_yaxis(ax):
    """Hide both the x- and y-axis of *ax*."""
    x_axis = ax.axes.get_xaxis()
    x_axis.set_visible(False)
    y_axis = ax.axes.get_yaxis()
    y_axis.set_visible(False)


# def remove_all_twin_ax_lines(twin_ax):
#     for ix, line in enumerate(twin_ax.lines):
#         try:
#             twin_ax.lines[ix].remove()
#         except:
#             pass
#     return twin_ax

@contextlib.contextmanager
def style_context(rc: dict):
    """Use the rcParams ``rc`` in the block, then put back these keys only.

    Use it in place of :func:`matplotlib.pyplot.rc_context` to style the
    figures of one plot method. ``rc_context`` puts back every rcParam. The
    first pyplot figure of a session loads the backend, maybe in the block:
    the Jupyter inline backend then switches on interactive mode, and
    ``rc_context`` switched it off again. The notebook then showed no figure
    after the first one.

    Args:
        rc: ``{rcParam: value}`` for the figures made in the block.
    """
    import matplotlib as mpl
    old = {key: mpl.rcParams[key] for key in rc}
    mpl.rcParams.update(rc)
    try:
        yield
    finally:
        mpl.rcParams.update(old)


def default_format(ax,
                   ax_labels_fontsize: float = theme.AX_LABELS_FONTSIZE,
                   ax_labels_fontcolor: str = theme.AX_LABELS_FONTCOLOR,
                   ax_labels_fontweight=theme.AX_LABELS_FONTWEIGHT,
                   ax_xlabel_txt=False,
                   ax_ylabel_txt=False,
                   spines_lw: float = None,
                   txt_ylabel_units=False,
                   ticks_width=theme.TICKS_WIDTH,
                   ticks_length=theme.TICKS_LENGTH,
                   ticks_direction=theme.TICKS_DIRECTION,
                   ticks_labels_fontsize=theme.TICKS_LABELS_FONTSIZE,
                   color='black',
                   facecolor='white',
                   showgrid: bool = True) -> None:
    """Apply default format to ax"""
    # Facecolor
    ax.set_facecolor(facecolor)

    # Ticks
    format_ticks(ax=ax, width=ticks_width, length=ticks_length,
                 direction=ticks_direction, color=color,
                 labelsize=ticks_labels_fontsize)

    # Spines
    format_spines(ax=ax, color=color, lw=spines_lw)

    # Set x-label. The "no label" default for these parameters is False, which
    # matplotlib renders literally as the string "False" - pass an empty label.
    ax.set_xlabel(ax_xlabel_txt if ax_xlabel_txt else '', color=ax_labels_fontcolor,
                  fontsize=ax_labels_fontsize, fontweight=ax_labels_fontweight)

    # Set y-label
    if ax_ylabel_txt and txt_ylabel_units:
        _ax_ylabel_txt = f"{ax_ylabel_txt}  {txt_ylabel_units}"
    elif ax_ylabel_txt and not txt_ylabel_units:
        _ax_ylabel_txt = f"{ax_ylabel_txt}"
    else:
        _ax_ylabel_txt = ''
    ax.set_ylabel(_ax_ylabel_txt, color=ax_labels_fontcolor, fontsize=ax_labels_fontsize,
                  fontweight=ax_labels_fontweight)

    # Grid
    if showgrid:
        default_grid(ax=ax)
    else:
        ax.grid(False)


def format_ticks(ax, width, length, direction, color, labelsize):
    """Apply consistent tick width/length/direction/colour/label size on both axes."""
    ax.tick_params(axis='x', width=width, length=length, direction=direction,
                   colors=color, labelsize=labelsize)
    ax.tick_params(axis='y', width=width, length=length, direction=direction,
                   colors=color, labelsize=labelsize)
    show_ticks_on_all_spines(ax)
    # from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
    # ax.xaxis.set_minor_locator(AutoMinorLocator())


def format_spines(ax, color, lw):
    """Set the colour and line width of all four spines."""
    lw = theme.LINEWIDTH_SPINES if not lw else lw
    spines = ['top', 'bottom', 'left', 'right']
    for spine in spines:
        ax.spines[spine].set_color(color)
        ax.spines[spine].set_linewidth(lw)
    return None


def non_numeric_error(ax):
    """Draw a centred 'data are non-numeric' message in place of a plot."""
    # `ax.text`, not `plt.text`: pyplot draws on its own current figure, so with
    # `transform=ax.transAxes` the message was positioned in this axes' coordinates
    # but landed on a different figure.
    ax.text(0.5, 0.5, 'Sorry, no plot. Data are non-numeric.', horizontalalignment='center',
            verticalalignment='center', transform=ax.transAxes, bbox=dict(facecolor='red', alpha=0.5))


def drop_infinite(series: Series) -> tuple[Series, int]:
    """Return *series* without its +inf and -inf records, and the number removed.

    Missing values (NaN) stay. Without infinite values the same object is
    returned, so finite data take the same path as before.
    """
    is_inf = np.isinf(series.to_numpy(dtype=float, na_value=np.nan))
    n_inf = int(is_inf.sum())
    return (series[~is_inf] if n_inf else series), n_inf


def no_values_note(ax, text: str):
    """Write *text* in the centre of an axes that has nothing to plot."""
    ax.text(0.5, 0.5, text, size=16, color="black", transform=ax.transAxes,
            horizontalalignment='center', verticalalignment='center')


def clear_ax(ax):
    """Clear all artists from *ax*."""
    ax.clear()


def pause(interval):
    """
    Adjusted from matplotlib source code

    Pause for *interval* seconds.
    If there is an active figure, it will be updated and displayed before the
    pause, and the gui event loop (if any) will run during the pause.
    This can be used for crude animation.  For more complex animation, see
    :mod:`matplotlib.animation`.

    Notes
    -----
    This function is experimental; its behavior may be changed or extended in a
    future release.
    """
    manager = _pylab_helpers.Gcf.get_active()
    if manager is not None:
        canvas = manager.canvas
        if canvas.fig.stale:
            canvas.draw_idle()
        # plt.show(block=False)
        canvas.start_event_loop(interval)
        canvas.stop_event_loop()  # added by me
    else:
        time.sleep(interval)


def make_secondary_yaxis(ax):
    """Create and return a secondary (twin) y-axis on the right spine."""
    # Secondary y-axis
    twin_ax = ax.twinx()
    ax_offset = 1
    twin_ax.spines["right"].set_position(("axes", ax_offset))
    make_patch_spines_invisible(ax=twin_ax)
    twin_ax.spines["right"].set_visible(True)

    return twin_ax


def has_twin(ax):
    """Return True if *ax* already has a twin axis sharing its bounding box."""
    # Check if axis already has a secondary axis
    # https://stackoverflow.com/questions/36209575/how-to-detect-if-a-twin-axis-has-been-generated-for-a-matplotlib-axis
    for other_ax in ax.figure.axes:
        if other_ax is ax:
            continue
        if other_ax.bbox.bounds == ax.bbox.bounds:
            return True
    return False


def set_marker_color(current_color_ix, plot_color_list, current_marker_ix, plot_marker_list):
    """ Change to next color and next marker type. """
    current_color_ix += 1  # ix 0 and 1 for quality A1 and A2, respectively
    current_color_ix = \
        current_color_ix + 1 if current_color_ix < len(plot_color_list) - 1 else 0
    current_marker_ix = \
        current_marker_ix + 1 if current_marker_ix < len(plot_marker_list) - 1 else 0
    return current_color_ix, current_marker_ix


## Dark colors:
# ax.set_facecolor('#29282d')
# ax.tick_params(axis='x', width=1, length=6, direction='in', colors='#999c9f')
# ax.tick_params(axis='y', colors='#999c9f', width=1, length=6, direction='in')
# format_spines(ax=ax, color='#444444', lw=1)


def nice_date_ticks(ax, minticks: int = 3, maxticks: int = 9, which: Literal['x', 'y'] = 'x', locator: str = 'auto'):
    """ Nice format for date ticks. """
    # years = mdates.YearLocator(base=3, month=12, day=31)
    # yearss_fmt = mdates.DateFormatter('%dn%bn%Y')
    # ax.xaxis.set_major_locator(years)
    # ax.xaxis.set_major_formatter(years_fmt)

    if locator == 'year':
        locator = mdates.YearLocator(base=3, month=12, day=31)
        formatter = mdates.DateFormatter('%Y')
    elif locator == 'month':
        locator = mdates.MonthLocator()
        formatter = mdates.DateFormatter('%b')
    elif locator == 'hour':
        # locator = mdates.AutoDateLocator(minticks=minticks, maxticks=maxticks)
        # locator = mdates.HourLocator()
        locator = mdates.HourLocator(byhour=[6, 12, 18])
        formatter = mdates.DateFormatter('%H')
    elif locator == 'auto':
        locator = mdates.AutoDateLocator(minticks=minticks, maxticks=maxticks)
        formatter = mdates.ConciseDateFormatter(locator, show_offset=False)

    if which == 'y':
        ax.yaxis.set_major_locator(locator)
        ax.yaxis.set_major_formatter(formatter)
    elif which == 'x':
        # formatter.formats = ['%H:%M']
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
    return None


#: A collection with more points than this is left out of matplotlib's own
#: 'best' search and tested as one array instead (see _ArrayOffsetsLegend).
_LEGEND_BEST_MAX_POINTS = 10_000

#: A line with more vertices than this, and display x that never decreases, is
#: scored in the 'best' search only where a candidate box can reach it (see
#: _SortedLine).
_LEGEND_SORTED_MIN_VERTICES = 2000


class _SortedLine:
    """Display path of a long line with x that never decreases, scored per x-slice.

    matplotlib scores a line against a candidate box with
    ``box.count_contains(vertices)`` plus ``path.intersects_bbox(box,
    filled=False)``, two passes over every vertex. Only the vertices with x
    inside the box can be counted, and only segments that reach the box's x
    range can cross it. ``intersects_bbox`` skips non-finite vertices and joins
    the finite ones on either side, so the slice starts at the last finite
    vertex before the box and ends at the first vertex after it. Scoring that
    slice gives the same value.
    """

    def __init__(self, vertices, finite):
        self.vertices = vertices
        # A non-finite vertex takes the x of the last finite one before it, so
        # the keys never decrease and searchsorted finds the slice.
        self.keys = np.maximum.accumulate(np.where(finite, vertices[:, 0], -np.inf))
        self.prev_finite = np.maximum.accumulate(np.where(finite, np.arange(len(vertices)), -1))

    def score(self, box) -> int:
        """Same value as matplotlib's two tests on the whole line."""
        lo = int(np.searchsorted(self.keys, box.x0, side='left'))
        hi = int(np.searchsorted(self.keys, box.x1, side='right'))
        start = max(int(self.prev_finite[lo - 1]), 0) if lo > 0 else 0
        sub = self.vertices[start:hi + 1]
        return box.count_contains(sub) + MplPath(sub).intersects_bbox(box, filled=False)


def _split_sorted_lines(lines: list) -> tuple[list, list]:
    """Separate the long display paths with x that never decreases from the others."""
    plain, sorted_lines = [], []
    for path in lines:
        vertices = path.vertices
        if path.codes is None and len(vertices) > _LEGEND_SORTED_MIN_VERTICES:
            finite = np.isfinite(vertices).all(axis=1)
            x = vertices[finite, 0]
            # An all-NaN line stays with matplotlib: its segment test then
            # looks at a vertex that is not in the data.
            if len(x) and (np.diff(x) >= 0).all():
                sorted_lines.append(_SortedLine(vertices, finite))
                continue
        plain.append(path)
    return plain, sorted_lines


class _ArrayOffsetsLegend(Legend):
    """A `Legend` with a ``loc='best'`` search that stays fast for large scatters and long lines.

    To place a legend at 'best', matplotlib tests up to nine candidate
    positions against the data, twice per draw. ``_auto_legend_data`` collects
    the points of every collection into a Python list with one small array
    per point, and each candidate turns that list back into an array to count
    the points it would cover. For 175,000 points one search takes a tenth
    of a second or more.

    When the axes holds a collection with more than
    ``_LEGEND_BEST_MAX_POINTS`` points, this class gathers the same data but
    keeps the points as one array, which the candidates count without any
    conversion. Every artist is treated as matplotlib treats it and the same
    points are counted, so the legend lands where matplotlib puts it and
    still moves away from the data after a zoom or pan. Below the limit
    matplotlib's own method runs unchanged.

    Each candidate also tests every vertex of every line twice. A time series
    on a date axis has display x that never decreases, and for such a line
    with more than ``_LEGEND_SORTED_MIN_VERTICES`` vertices only the slice a
    candidate can reach is tested (see :class:`_SortedLine`). Other lines are
    tested as matplotlib does.

    ``_auto_legend_data`` and ``_find_best_position`` are private, but the
    search has no public hook. The copies below follow matplotlib 3.10, and
    tests compare them with matplotlib's methods so a change there is noticed.
    If a private name they use is gone, matplotlib's method runs instead.
    """

    def _find_best_position(self, width, height, renderer):
        # Copy of matplotlib 3.10 Legend._find_best_position, except for the
        # long sorted lines. The badness is a sum of counts, so it is the same.
        try:
            get_anchored_bbox = self._get_anchored_bbox
            n_codes = len(self.codes)
            loc_used_default = self._loc_used_default
        except AttributeError:
            return super()._find_best_position(width, height, renderer)

        start_time = time.perf_counter()
        bboxes, lines, offsets = self._auto_legend_data(renderer)
        lines, sorted_lines = _split_sorted_lines(lines)
        bbox = Bbox.from_bounds(0, 0, width, height)

        candidates = []
        for idx in range(1, n_codes):
            l, b = get_anchored_bbox(idx, bbox, self.get_bbox_to_anchor(), renderer)
            legend_box = Bbox.from_bounds(l, b, width, height)
            badness = (sum(legend_box.count_contains(line.vertices) for line in lines)
                       + legend_box.count_contains(offsets)
                       + legend_box.count_overlaps(bboxes)
                       + sum(line.intersects_bbox(legend_box, filled=False) for line in lines)
                       + sum(line.score(legend_box) for line in sorted_lines))
            # The index favours lower codes in a tie, as in matplotlib
            candidates.append((badness, idx, (l, b)))
            if badness == 0:
                break

        _, _, (l, b) = min(candidates)

        if loc_used_default and time.perf_counter() - start_time > 1:
            _api.warn_external(
                'Creating legend with loc="best" can be slow with large '
                'amounts of data.')

        return l, b

    def _auto_legend_data(self, renderer):
        try:
            if any(len(c.get_offsets()) > _LEGEND_BEST_MAX_POINTS
                   for c in self.parent.collections
                   if not isinstance(c, PolyCollection)):
                return self._auto_legend_data_arrays(renderer)
        except AttributeError:
            pass
        return super()._auto_legend_data(renderer)

    def _auto_legend_data_arrays(self, renderer):
        # Mirrors Legend._auto_legend_data, except for the offsets.
        bboxes = []
        lines = []
        offsets = []
        for artist in self.parent._children:
            if isinstance(artist, Line2D):
                lines.append(
                    artist.get_transform().transform_path(artist.get_path()))
            elif isinstance(artist, Rectangle):
                bboxes.append(
                    artist.get_bbox().transformed(artist.get_data_transform()))
            elif isinstance(artist, Patch):
                lines.append(
                    artist.get_transform().transform_path(artist.get_path()))
            elif isinstance(artist, PolyCollection):
                lines.extend(artist.get_transform().transform_path(path)
                             for path in artist.get_paths())
            elif isinstance(artist, Collection):
                _, offset_trf, hoffsets, _ = artist._prepare_points()
                if len(hoffsets):
                    offsets.append(offset_trf.transform(hoffsets))
            elif isinstance(artist, Text):
                bboxes.append(artist.get_window_extent(renderer))
        offsets = np.concatenate(offsets) if offsets else np.empty((0, 2))
        return bboxes, lines, offsets


def default_legend(ax,
                   loc: int or str = 0,
                   facecolor='None',
                   edgecolor='None',
                   shadow=False,
                   ncol=1,
                   labelspacing=0.5,
                   textcolor=theme.COLOR_TXT_LEGEND,
                   bbox_to_anchor=None,
                   from_line_collection=False,
                   line_collection=None,
                   textsize: int = theme.FONTSIZE_TXT_LEGEND,
                   markerscale: float = None,
                   title: str = None):
    """Add a legend styled with the diive house defaults (transparent, configurable colour/columns)."""
    # fontP = FontProperties()
    # fontP.set_size('x-large')
    if from_line_collection:
        labs = [l.get_label() for l in line_collection]
        legend = ax.legend(line_collection, labs,
                           loc=loc, bbox_to_anchor=bbox_to_anchor, shadow=shadow,
                           ncol=ncol, facecolor=facecolor, edgecolor=edgecolor,
                           labelspacing=labelspacing, prop={'size': textsize},
                           markerscale=markerscale)

    else:
        legend = ax.legend(loc=loc, bbox_to_anchor=bbox_to_anchor, shadow=shadow,
                           ncol=ncol, facecolor=facecolor, edgecolor=edgecolor,
                           labelspacing=labelspacing, prop={'size': textsize},
                           markerscale=markerscale)

    if title:
        legend.set_title(title=title, prop={'size': textsize})

    for text in legend.get_texts():
        text.set_color(textcolor)

    # Same legend, but its 'best' search no longer slows down on large scatters.
    if type(legend) is Legend:
        legend.__class__ = _ArrayOffsetsLegend


def default_grid(ax):
    """Draw the diive default dashed grid."""
    ax.grid(True, ls='--', color=theme.COLOR_LINE_GRID, lw=theme.LINEWIDTH_SPINES, zorder=0)


def wheel_markers_7():
    """Return the 7 default marker styles used for cycling through series."""
    markers = ['o', '^', 'v', 's', 'D', '*', 'd']
    return markers


def add_ax_title_inside(txt, ax):
    """Place a title *txt* inside the axes at the top-left corner."""
    text = ax.text(0.01, 0.97, f"{txt}",
                   size=theme.FONTSIZE_HEADER_AXIS, color=theme.FONTCOLOR_HEADER_AXIS,
                   backgroundcolor='none', transform=ax.transAxes, alpha=1,
                   horizontalalignment='left', verticalalignment='top', zorder=99)
    return text


def add_zeroline_y(data: Series or DataFrame, ax):
    """Draw a horizontal zero line, but only when *data* spans both negative and positive values."""
    if isinstance(data, DataFrame):
        # Min/max across all columns in DataFrame
        _min = data.min().min()
        _max = data.max().max()
    else:
        # Min/max for Series
        _min = data.min()
        _max = data.max()
    if (_min < 0) & (_max > 0):
        ax.axhline(0, lw=theme.LINEWIDTH_ZERO, color=theme.COLOR_LINE_ZERO, zorder=98)


def remove_line(line):
    """Remove a matplotlib line if it exists (no-op when None)."""
    if line is None:
        pass
    else:
        line.remove()


def set_xylim(ax, series):
    """Set x/y limits to the index and value range of *series* (no-op on empty/invalid data)."""
    try:
        ax.set_xlim(series.index.min(), series.index.max())
        ax.set_ylim(series.min(), series.max())
    except ValueError:
        pass


def quickplot(data: DataFrame or Series, hline: None or float = None, subplots: bool = True,
              title: str = None, saveplot: str or Path = None, showplot: bool = False,
              showstats: bool = True) -> None:
    """Quick exploratory plot of a Series/DataFrame/list of Series, one subplot per column (optional)."""
    if isinstance(data, Series):
        data = pd.DataFrame(data)
    elif isinstance(data, list):
        # Disambiguate duplicate names instead of keying a dict by them: callers
        # routinely pass several stages of the same variable (raw and corrected,
        # say), which share a name, and a dict silently kept only the last one —
        # dropping a panel and labelling the survivor with the dropped series' name.
        named, seen = [], {}
        for series in data:
            name = str(series.name)
            if name in seen:
                seen[name] += 1
                name = f"{name} ({seen[name]})"
            else:
                seen[name] = 1
            named.append(series.rename(name))
        data = pd.concat(named, axis=1)

    fig = plt.figure(figsize=(16, 9))

    # Number of plots in figure
    n_plotrows = len(data.columns) if subplots else 1

    gs = gridspec.GridSpec(n_plotrows, 1)  # rows, cols
    # gs.update(wspace=.2, hspace=0, left=.1, right=.9, top=.9, bottom=.1)

    # Create axis for each column
    axes = {}
    for a in range(0, n_plotrows):
        if a == 0:
            # Create plot in first row
            axes[a] = fig.add_subplot(gs[a, 0])
        else:
            # For other rows, use same x-axis scaling as for first row
            axes[a] = fig.add_subplot(gs[a, 0], sharex=axes[0])

    colors = theme.colors_12(400)
    for ix, col in enumerate(data.columns):
        ax = axes[ix] if subplots else axes[0]
        mean = data[col].mean()
        std = data[col].std()
        max = data[col].max()
        min = data[col].min()
        ax.plot(data.index, data[col],
                color=colors[ix], marker='o', markersize=6, markeredgecolor=colors[ix],
                label=f"{col}\n"
                      f"mean: {mean:.2f}±{std:.2f}\n"
                      f"min: {min:.2f}  |  max: {max:.2f}")
        ax.text(0.02, 0.98, title,
                size=theme.AX_LABELS_FONTSIZE, color='black', backgroundcolor='none', transform=ax.transAxes,
                alpha=1, horizontalalignment='left', verticalalignment='top')
        default_legend(ax=ax, facecolor='white')
        if hline:
            ax.axhline(hline, label=f"value: {hline}", ls='--')

    if saveplot:
        save_fig(fig=fig, path=saveplot, title=title)

    if showplot:
        fig.tight_layout()
        fig.show()


def save_fig(fig,
             title: str = "",
             path: Path or str = None,
             sanitize_filename: bool = False):
    """Save *fig* as a PNG named after *title* plus a timestamp.

    Spaces in the title become underscores. With ``sanitize_filename=True``
    only the alphanumeric characters of the title are kept. The file goes to
    *path*, or to the working directory when *path* is None.
    """
    # Use alphanumeric for savename

    title = "plot" if not title else title
    filename_out = title.replace(" ", "_")

    if sanitize_filename:
        filename_out = [character for character in title if character.isalnum()]
        filename_out = "".join(filename_out)

    _, cur_time = current_datetime(str_format='%Y%m%d-%H%M%S-%f')
    filename_out = f"{filename_out}_{cur_time}.png"
    if path:
        outfilepath = Path(path) / filename_out
    else:
        outfilepath = filename_out
    fig.savefig(outfilepath)
    info(f"Saved plot {outfilepath}")


def create_ax(facecolor: str = 'white',
              figsize: tuple[float, float] = (14, 8),
              dpi: int = 100):
    """Create figure and axis"""
    # Figure setup
    fig = plt.figure(facecolor=facecolor, figsize=figsize, dpi=dpi, layout='constrained')
    gs = gridspec.GridSpec(1, 1, figure=fig)  # rows, cols
    # gs.update(wspace=0.3, hspace=0.3, left=0.03, right=0.97, top=0.97, bottom=0.03)
    ax = fig.add_subplot(gs[0, 0])
    return fig, ax


def setup_figax(ax, figsize):
    """Return ``(fig, ax, showplot)``: reuse a given *ax*, or create a new figure of *figsize* if None."""
    # Create axis
    if ax:
        # If ax is given, plot directly to ax, no fig needed
        fig = None
        # self.ax = self.ax
        showplot = False
    else:
        # If no ax is given, create fig and ax and then show the plot
        fig, ax = create_ax(figsize=figsize)
        showplot = True
    return fig, ax, showplot


def n_legend_cols(n_legend_entries: int) -> int:
    """Set number of legend columns"""
    if 1 <= n_legend_entries <= 5:
        n_legend_cols = 1
    elif 6 <= n_legend_entries <= 15:
        n_legend_cols = 2
    else:
        n_legend_cols = 3
    return n_legend_cols


def example_quickplot():
    """Demo of :func:`quickplot` on bundled example VPD data."""
    from diive.configs.exampledata import load_exampledata_parquet
    df = load_exampledata_parquet()
    df = df.loc[df.index.year == 2021].copy()
    series = df['VPD_f'].copy()
    quickplot(data=series, showplot=True)


if __name__ == '__main__':
    example_quickplot()
