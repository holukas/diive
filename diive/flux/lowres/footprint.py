"""
FOOTPRINT: FLUX FOOTPRINT PREDICTION (FFP) OF KLJUN ET AL. (2015)
=================================================================

Two-dimensional flux footprint of a single record and footprint climatology of many records.

Part of the diive library: https://github.com/holukas/diive

Please cite the paper of the model when you use it:

    Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple two-dimensional
    parameterisation for Flux Footprint Prediction (FFP). Geoscientific Model Development,
    8(11), 3695-3713. https://doi.org/10.5194/gmd-8-3695-2015

The model is the simple parameterisation of Kljun et al. (2015). Both functions reproduce
the Python implementation of the authors (FFP version 1.42) bitwise on valid input:

- ``ffp_footprint`` follows ``FFP``: crosswind-integrated footprint on the scaled grid,
  the 2-D footprint in the along-wind frame, optionally rotated into the wind direction.
- ``ffp_climatology`` follows ``FFP_climatology``: footprints on a fixed physical grid,
  rotated per record, averaged and smoothed twice with a 3x3 kernel.

The climatology is faster than the reference without changing a bit of the result. It
computes only the cells within 90 degrees of each wind direction (the others get no
footprint), and worker processes split the grid into blocks of cells. Each block adds
the records in their order, so every cell gets the same sum as in the reference. The
numerics live in ``diive.core.funcs.ffp_kernel``, which the workers import without the
rest of ``diive.flux``.

Deliberate deviations. Only the first three change results of valid input:

- ``ffp_climatology`` with ``nx`` and ``ny`` but without ``domain`` or ``dx`` computes the
  cell height from ``ny``. The reference computes it from ``nx``, so for ``nx != ny`` it
  integrated the contour levels with the wrong cell area and missed contour lines.
- ``ffp_climatology`` with a ``dx`` (or ``dy``) that does not divide the domain (given or
  the default 2 km) integrates the contour levels with the spacing of the grid it builds,
  ``(xmax - xmin) / nx``. The reference integrates with the given ``dx``, so its contours
  held more than ``r`` (domain +-300 m, ``dx`` 7 m: 1.7 % more).
- An ``rs`` list counts as percent only when a value is above 1. The reference also took
  a list of fractions that contains 1.0 as percent and divided every value by 100. Now
  1.0 (100 %) is dropped like any value above 90 %.

- Invalid input raises ``ValueError`` in ``ffp_footprint`` (the reference prints a
  message and continues with the invalid values). ``ffp_climatology`` skips invalid
  records as the reference does, and also records that the reference does not catch:

  - A missing (NaN) input. In the reference a missing ``h`` or ``wind_dir`` gives a
    zero footprint that still counts in ``n``, a missing ``ustar`` or ``sigmav`` fills
    the upwind half of the domain with NaN, and a missing ``ol`` reuses the stability of
    the record before (or stops at the first record).
  - An infinite ``zm``, ``z0``, ``umean``, ``sigmav`` or ``ustar``, which in the
    reference fills cells with NaN or adds a zero footprint. An infinite ``h`` or ``ol``
    is valid.
  - ``zm = h``, where the reference adds a zero footprint (``ffp_footprint`` raises
    ``ValueError`` instead of ``ZeroDivisionError``).
  - ``log(zm / z0) - psi_f <= 0``, where the reference stops with an exception.
  - ``ol = 0`` or ``umean <= 0``, where the reference stops or returns a meaningless
    footprint.

  When no record is valid, the error names the most common reason.

- ``rs`` values above 90 % are dropped with a warning in both functions (the reference
  ``FFP`` stops instead). An empty ``rs`` or a value that is missing or not above 0
  raises ``ValueError``.
- Grid arguments: ``nx`` and ``ny`` may be whole floats (``500.0``) and ``domain`` a
  tuple or array, which the reference ignores without a message (it then uses its
  default grid). A grid value that is not positive, not finite or reversed raises
  ``ValueError``.
- ``smooth_data=False`` (or 0) turns smoothing off. The reference smooths unless it is
  None.
- ``ffp_footprint`` with both ``z0`` and ``umean`` uses ``z0`` and checks it. The
  reference also uses ``z0`` but skips its checks.
- Cropping keeps the orientation of the uncropped output and keeps the index ranges
  inside the grid. The reference ``FFP`` returns cropped arrays transposed, and both
  reference functions stop when the cropped range reaches the edge of the grid.
- A rotated single footprint with a contour line at the edge of the grid skips that
  line. The reference stops with a ``TypeError``.
- Contour lines come from contourpy with the settings of ``matplotlib.pyplot.contour``
  (same vertices), without creating a pyplot figure.

Kept as in the reference:

- The range of the model: ``zm`` above ``12.5 z0`` (roughness sublayer) and below ``h``.
  Kljun et al. (2015, Eq. 27) give the stricter ``20 z0 < zm < 0.8 h`` as the range in
  which the model was tested.
- For ``abs(ol)`` above 5000 m the crosswind spread uses the neutral limit of the
  reference (``ol = -1E6``), so ``sigma_y`` jumps there. For zm 20 m, h 1500 m and
  z0 0.15 m the 80 % contour reaches 129 m to the side of the wind axis at
  ``ol = 4999`` m and 71 m at 5001 m, and its reach along the wind does not change. The formula of the paper (after Eq. 13) is
  continuous in ``ol``. Few records lie there, and the parity with the reference is
  kept.
"""

# Third-party code: this module contains code ported from
# - FFP v1.42 (Copyright (c) 2015 - 2025 Natascha Kljun, ISC-style license).
# The license texts are in NOTICE.md in the diive repository.

import numbers
import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from numpy import ma

from diive.core.funcs.ffp_kernel import (A as _A, AC as _AC, B as _B, BC as _BC, C as _C, CC as _CC,
                                         D as _D, K as _K, XSTAR_END as _XSTAR_END,
                                         climatology_block, psi_f as _psi_f,
                                         scale_const as _scale_const)
from diive.core.utils.console import Progress, warn

# Cells per block of the climatology. Small blocks keep the temporaries in the cache.
_CHUNK = 8192
# Fewer records per worker do not pay for starting the worker processes
_MIN_RECORDS_PER_WORKER = 50

DEFAULT_RS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


@dataclass(frozen=True)
class FFPFootprint:
    """Footprint of a single record (``ffp_footprint``).

    Attributes:
        x_ci_max: Distance of the footprint peak from the tower (m).
        x_ci: Distances of the crosswind-integrated footprint (m).
        f_ci: Crosswind-integrated footprint (m-1).
        x_2d: x grid of the 2-D footprint (m), rotated if a wind direction was given.
            Axis 0 runs along the wind, axis 1 across it.
        y_2d: y grid of the 2-D footprint (m), rotated if a wind direction was given.
        f_2d: 2-D footprint (m-2).
        rs: Source-area fractions of the contour lines, ascending.
        fr: Footprint value of each contour line, None where the line reaches the
            edge of the grid.
        xr: x vertices of each contour line (m), None where ``fr`` is None.
        yr: y vertices of each contour line (m), None where ``fr`` is None.
    """
    x_ci_max: float
    x_ci: np.ndarray = field(repr=False)
    f_ci: np.ndarray = field(repr=False)
    x_2d: np.ndarray = field(repr=False)
    y_2d: np.ndarray = field(repr=False)
    f_2d: np.ndarray = field(repr=False)
    rs: list | None = None
    fr: list | None = None
    xr: list | None = field(default=None, repr=False)
    yr: list | None = field(default=None, repr=False)


@dataclass(frozen=True)
class FFPClimatology:
    """Footprint climatology of many records (``ffp_climatology``).

    Attributes:
        x_2d: x grid (m, positive towards east), from ``numpy.meshgrid``.
        y_2d: y grid (m, positive towards north).
        fclim_2d: Mean footprint of all valid records (m-2), smoothed if requested.
        n: Number of footprints in the climatology.
        valid: Per record, True if its footprint is in the climatology.
        rs: Source-area fractions of the contour lines, ascending.
        fr: Footprint value of each contour line, None where the line reaches the
            edge of the domain.
        xr: x vertices of each contour line (m), None where ``fr`` is None.
        yr: y vertices of each contour line (m), None where ``fr`` is None.
    """
    x_2d: np.ndarray = field(repr=False)
    y_2d: np.ndarray = field(repr=False)
    fclim_2d: np.ndarray = field(repr=False)
    n: int
    valid: np.ndarray = field(repr=False)
    rs: list | None = None
    fr: list | None = None
    xr: list | None = field(default=None, repr=False)
    yr: list | None = field(default=None, repr=False)


def ffp_footprint(zm: float, h: float, ol: float, sigmav: float, ustar: float, *,
                  z0: float = None, umean: float = None, wind_dir: float = None,
                  rs=DEFAULT_RS, rslayer: bool = False, nx: int = 1000,
                  crop: bool = False, verbose: int | bool | None = None) -> FFPFootprint:
    """Flux footprint of a single record (Kljun et al. 2015).

    Use it also to find a domain large enough for ``ffp_climatology``.

    Please cite the paper of the model when you use it: Kljun et al. (2015), see
    References.

    Args:
        zm: Measurement height above displacement height, z - d (m).
        h: Boundary-layer height (m), above 10 m.
        ol: Obukhov length (m).
        sigmav: Standard deviation of the lateral wind velocity (m s-1).
        ustar: Friction velocity (m s-1), above 0.1.
        z0: Roughness length (m). Either ``z0`` or ``umean`` is needed. If both are
            given, ``z0`` is used.
        umean: Mean wind speed at ``zm`` (m s-1).
        wind_dir: Wind direction (degrees, 0-360) to rotate the footprint into.
            None keeps the footprint along the positive x axis.
        rs: Source-area fraction(s) for contour lines, as fractions (0.8) or percent
            (80), above 0 and at most 90 %. A list counts as percent when one of its
            values is above 1. A single value in (0.9, 1] or (90, 100] becomes 90 %,
            other values above 90 % are dropped with a warning. None gives no contour
            lines.
        rslayer: If True, also calculate the footprint when ``zm`` lies in the
            roughness sublayer (``zm <= 12.5 * z0``), where the model gives only a
            rough estimate.
        nx: Number of grid elements of the scaled footprint, at least 600.
        crop: Crop the grid to the largest contour line in ``rs`` (80 % if ``rs`` is
            None).
        verbose: Verbosity of warnings.

    Returns:
        FFPFootprint

    Raises:
        ValueError: If an input is missing, not finite or outside the range of the
            model, or ``rs`` is empty or holds a value that is not above 0.

    Example:
        See ``examples/flux/lowres/flux_footprint.py``.

    References:
        Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple two-dimensional
        parameterisation for Flux Footprint Prediction (FFP). Geoscientific Model Development,
        8(11), 3695-3713. https://doi.org/10.5194/gmd-8-3695-2015
    """
    if umean is not None and z0 is not None:
        umean = None
    _check_inputs(ustar, sigmav, h, ol, wind_dir, zm, z0, umean, rslayer, verbose,
                  wind_dir_required=False)
    if nx < 600:
        raise ValueError("nx must be at least 600.")
    rs = _normalize_rs(rs, verbose)

    # Scaled X* and crosswind-integrated scaled F*
    xstar_ci_param = np.linspace(_D, _XSTAR_END, nx + 2)
    xstar_ci_param = xstar_ci_param[1:]
    fstar_ci_param = _A * (xstar_ci_param - _D) ** _B * np.exp(-_C / (xstar_ci_param - _D))
    ind_notnan = ~np.isnan(fstar_ci_param)
    fstar_ci_param = fstar_ci_param[ind_notnan]
    xstar_ci_param = xstar_ci_param[ind_notnan]

    # Scaled sig_y*
    sigystar_param = _AC * np.sqrt(_BC * xstar_ci_param ** 2 / (1 + _CC * xstar_ci_param))

    # Real-scale x and f_ci
    if z0 is not None:
        psi_f = _psi_f(zm, ol)
        if not np.log(zm / z0) - psi_f > 0:
            raise ValueError("log(zm / z0) - psi_f must be positive.")
        x = xstar_ci_param * zm / (1. - (zm / h)) * (np.log(zm / z0) - psi_f)
        x_ci = x
        f_ci = fstar_ci_param / zm * (1. - (zm / h)) / (np.log(zm / z0) - psi_f)
    else:
        x = xstar_ci_param * zm / (1. - zm / h) * (umean / ustar * _K)
        x_ci = x
        f_ci = fstar_ci_param / zm * (1. - zm / h) / (umean / ustar * _K)

    # Peak location
    xstarmax = -_C / _B + _D
    if z0 is not None:
        x_ci_max = xstarmax * zm / (1. - (zm / h)) * (np.log(zm / z0) - psi_f)
    else:
        x_ci_max = xstarmax * zm / (1. - (zm / h)) * (umean / ustar * _K)

    # Real-scale sig_y
    sigy = sigystar_param / _scale_const(zm, ol) * zm * sigmav / ustar
    sigy[sigy < 0] = np.nan

    # Real-scale f(x, y). Row by row: the vectorized form differs in the last bit.
    dx = x_ci[2] - x_ci[1]
    y_pos = np.arange(0, (len(x_ci) / 2.) * dx * 1.5, dx)
    f_pos = np.empty((len(f_ci), len(y_pos)))
    for ix in range(len(f_ci)):
        f_pos[ix, :] = f_ci[ix] * 1 / (np.sqrt(2 * np.pi) * sigy[ix]) * np.exp(-y_pos ** 2 / (2 * sigy[ix] ** 2))

    # Negative y by symmetry
    y = np.concatenate((-y_pos[::-1][:-1], y_pos))
    f_2d = np.concatenate((f_pos[:, ::-1][:, :-1], f_pos), axis=1)
    x_2d = np.tile(x[:, None], (1, len(y)))
    y_2d = np.tile(y, (len(x), 1))

    # Contour lines of the R% source areas, starting at the peak
    dy = dx
    frs = xrs = yrs = None
    if rs is not None:
        frs, xrs, yrs = _contours(x_2d, y_2d, f_2d, dx, dy, rs)

    if crop:
        crop_x, crop_y = _crop_contour(x_2d, y_2d, f_2d, dx, dy, rs, xrs, yrs)
        if crop_x is None:
            warn("No contour line inside the grid, the footprint is not cropped.", verbose=verbose)
        else:
            irange = _crop_range(x_2d[:, 0], crop_x, len(x_2d[:, 0]))
            jrange = _crop_range(y_2d[0], crop_y, len(y_2d[0]))
            ix = np.ix_(irange, jrange)
            x_2d, y_2d, f_2d = x_2d[ix], y_2d[ix], f_2d[ix]

    # Rotate into the wind direction
    if wind_dir is not None:
        wind_dir = wind_dir * np.pi / 180.
        x_2d, y_2d = _rotate(x_2d, y_2d, wind_dir)
        if rs is not None:
            for i in range(len(rs)):
                if xrs[i] is None:
                    continue
                xrs[i], yrs[i] = _rotate(xrs[i], yrs[i], wind_dir)

    return FFPFootprint(x_ci_max=x_ci_max, x_ci=x_ci, f_ci=f_ci, x_2d=x_2d, y_2d=y_2d,
                        f_2d=f_2d, rs=rs, fr=frs, xr=xrs, yr=yrs)


def ffp_climatology(zm, h, ol, sigmav, ustar, wind_dir, *, z0=None, umean=None,
                    domain=None, dx: float = None, dy: float = None, nx: int = None,
                    ny: int = None, rs=DEFAULT_RS, rslayer: bool = False,
                    smooth_data: bool = True, crop: bool = False, n_jobs: int = -1,
                    verbose: int | bool | None = None) -> FFPClimatology:
    """Footprint climatology of many records (Kljun et al. 2015).

    Calculates the footprint of each record on a fixed grid around the tower at
    (0, 0), rotated into its wind direction, and averages all valid footprints.
    Records with a missing or invalid input are skipped.

    Please cite the paper of the model when you use it: Kljun et al. (2015), see
    References.

    All per-record inputs take a scalar or a sequence (list, array, Series) of one
    value per record. ``zm``, ``h``, ``z0`` and ``umean`` may also be a single value
    for all records.

    Args:
        zm: Measurement height above displacement height, z - d (m).
        h: Boundary-layer height (m), above 10 m. One value per record or a single
            value for all records.
        ol: Obukhov length (m).
        sigmav: Standard deviation of the lateral wind velocity (m s-1).
        ustar: Friction velocity (m s-1), above 0.1.
        wind_dir: Wind direction (degrees, 0-360).
        z0: Roughness length (m). Either ``z0`` or ``umean`` is needed. If ``z0`` is
            given, ``umean`` is ignored.
        umean: Mean wind speed at ``zm`` (m s-1).
        domain: Domain ``[xmin, xmax, ymin, ymax]`` (m). Takes precedence over
            ``nx``/``ny``.
        dx: Cell size in x (m). ``dy`` defaults to ``dx``. Takes precedence over
            ``nx``/``ny`` when ``domain`` is given. A ``dx`` that does not divide the
            domain gives ``int(width / dx)`` cells of the width divided by that number.
        dy: Cell size in y (m).
        nx: Number of cells in x, a whole number. ``ny`` defaults to ``nx``.
        ny: Number of cells in y.
        rs: Source-area fraction(s) for contour lines, as in ``ffp_footprint``.
        rslayer: If True, keep records with ``zm`` in the roughness sublayer.
        smooth_data: Smooth the climatology twice with a 3x3 kernel.
        crop: Crop the grid to the largest contour line in ``rs`` (80 % if ``rs`` is
            None).
        n_jobs: Number of worker processes. Negative values count back from all
            cores as in joblib: -1 all cores, -2 all but one. Runs with fewer than 50
            records per worker, or fewer blocks of cells than workers, use fewer
            workers. The result does not depend on it.
        verbose: Verbosity of progress lines and warnings.

    Without ``domain``, ``dx`` and ``nx`` the grid is 2 km x 2 km with 2 m cells.
    Without ``domain`` but with ``dx`` and ``nx`` it is centred on the tower. With
    only one of them the domain is 2 km x 2 km.

    A climatology that is zero in every cell (no footprint reaches the domain, for
    example a domain that leaves out the tower) comes with a warning.

    Returns:
        FFPClimatology

    Raises:
        ValueError: If no record gives a valid footprint (the message names the most
            common reason), the inputs have different lengths, ``n_jobs`` is 0, or a
            grid value is not positive, not finite or reversed (``xmax <= xmin``), or
            ``dx`` is larger than the domain.

    Example:
        See ``examples/flux/lowres/flux_footprint.py``.

    References:
        Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple two-dimensional
        parameterisation for Flux Footprint Prediction (FFP). Geoscientific Model Development,
        8(11), 3695-3713. https://doi.org/10.5194/gmd-8-3695-2015
    """
    zms, hs, ols, sigmavs, ustars, wind_dirs = [np.asarray(v, dtype=float).ravel()
                                                for v in (zm, h, ol, sigmav, ustar, wind_dir)]
    ts_len = len(ustars)
    if any(len(v) != ts_len for v in (sigmavs, wind_dirs, ols)):
        raise ValueError("ol, sigmav, ustar and wind_dir must have the same length.")
    zms = _per_record(zms, ts_len, 'zm')
    hs = _per_record(hs, ts_len, 'h')
    if z0 is not None:
        z0s = _per_record(np.asarray(z0, dtype=float).ravel(), ts_len, 'z0')
        umeans = None
    elif umean is not None:
        umeans = _per_record(np.asarray(umean, dtype=float).ravel(), ts_len, 'umean')
        z0s = None
    else:
        raise ValueError("Either z0 or umean is needed.")

    if not isinstance(n_jobs, numbers.Integral) or n_jobs == 0:
        raise ValueError("n_jobs must be a whole number other than 0 (-1 for all cores).")
    rs = _normalize_rs(rs, verbose)
    xmin, xmax, ymin, ymax, dx, dy, nx, ny = _resolve_domain(domain, dx, dy, nx, ny)

    # Cartesian and polar grid, north up and angles clockwise
    x = np.linspace(xmin, xmax, nx + 1)
    y = np.linspace(ymin, ymax, ny + 1)
    x_2d, y_2d = np.meshgrid(x, y)
    rho = np.sqrt(x_2d ** 2 + y_2d ** 2)
    theta = np.arctan2(x_2d, y_2d)

    # Cells sorted by angle: the cells within 90 degrees of a wind direction, the only
    # ones a footprint can reach, are then one or two contiguous slices.
    order = np.argsort(theta, axis=None, kind='stable')
    theta_sorted = theta.ravel()[order]
    rho_sorted = rho.ravel()[order]

    valid = np.zeros(ts_len, dtype=bool)
    records = []
    reasons = Counter()  # why records were skipped
    for i in range(ts_len):
        # Python floats, as the reference receives them from lists
        rec = dict(ustar=float(ustars[i]), sigmav=float(sigmavs[i]), h=float(hs[i]),
                   ol=float(ols[i]), wind_dir=float(wind_dirs[i]), zm=float(zms[i]),
                   z0=None if z0s is None else float(z0s[i]),
                   umean=None if umeans is None else float(umeans[i]))
        try:
            _check_inputs(**rec, rslayer=rslayer, verbose=0, wind_dir_required=True)
        except ValueError as exc:
            reasons[str(exc)] += 1
            continue
        if rec['z0'] is not None and not (np.log(rec['zm'] / rec['z0']) - _psi_f(rec['zm'], rec['ol'])) > 0:
            reasons["log(zm / z0) - psi_f must be positive."] += 1
            continue
        valid[i] = True
        wind_dir_rad = rec['wind_dir'] * np.pi / 180.
        slices = _upwind_slices(theta_sorted, wind_dir_rad)
        records.append([wind_dir_rad, rec['ustar'], rec['sigmav'], rec['h'], rec['ol'], rec['zm'],
                        np.nan if rec['z0'] is None else rec['z0'],
                        np.nan if rec['umean'] is None else rec['umean'],
                        *[v for sl in slices for v in sl], *[0] * (4 - 2 * len(slices))])
    # One array, which joblib shares with the workers instead of copying it per task
    records = np.array(records, dtype=float)

    n = int(valid.sum())
    if n == 0:
        raise ValueError("No valid footprint was calculated. " + _skip_reason(reasons, ts_len))
    if n < ts_len:
        warn(f"{ts_len - n} of {ts_len} records skipped (missing or invalid input). "
             + _skip_reason(reasons, ts_len - n), verbose=verbose)

    # Each task is one block of cells and adds the records in their order, so every
    # cell sums its footprints as the reference does. Many small tasks keep fast and
    # slow cores busy until the end.
    blocks = [(b0, theta_sorted[b0:b0 + _CHUNK], rho_sorted[b0:b0 + _CHUNK])
              for b0 in range(0, theta_sorted.size, _CHUNK)]
    # Negative n_jobs as in joblib: -1 all cores, -2 all but one
    n_workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1) + 1 + n_jobs
    n_workers = max(1, min(n_workers, n // _MIN_RECORDS_PER_WORKER, len(blocks)))
    progress = Progress(f"Footprint climatology, {n} records", len(blocks), verbose=verbose)
    if n_workers == 1:
        results = (climatology_block(block, records, z0s is not None) for block in blocks)
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_workers, return_as='generator_unordered')(
            delayed(climatology_block)(block, records, z0s is not None) for block in blocks)
    acc = np.empty(theta_sorted.size)
    for b0, acc_block in results:
        progress.step()
        acc[b0:b0 + acc_block.size] = acc_block
    progress.done()

    fclim_2d = np.empty(acc.size)
    fclim_2d[order] = acc
    fclim_2d = fclim_2d.reshape(x_2d.shape)

    fclim_2d = fclim_2d / n
    if not (fclim_2d > 0).any():
        warn("The climatology is zero in every cell: no footprint reaches the domain. "
             "Check that the domain holds the tower and is large enough for zm.",
             verbose=verbose)
    if smooth_data:
        from scipy.signal import convolve2d
        skernel = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]])
        fclim_2d = convolve2d(fclim_2d, skernel, mode='same')
        fclim_2d = convolve2d(fclim_2d, skernel, mode='same')

    frs = xrs = yrs = None
    if rs is not None:
        frs, xrs, yrs = _contours(x_2d, y_2d, fclim_2d, dx, dy, rs)
        if any(fr is None for fr in frs):
            warn("Not all contour lines lie inside the domain.", verbose=verbose)

    if crop:
        crop_x, crop_y = _crop_contour(x_2d, y_2d, fclim_2d, dx, dy, rs, xrs, yrs)
        if crop_x is None:
            warn("No contour line inside the domain, the climatology is not cropped.",
                 verbose=verbose)
        else:
            jrange = _crop_range(y_2d[:, 0], crop_y, y_2d.shape[0])
            irange = _crop_range(x_2d[0, :], crop_x, x_2d.shape[1])
            ix = np.ix_(jrange, irange)
            x_2d, y_2d, fclim_2d = x_2d[ix], y_2d[ix], fclim_2d[ix]

    return FFPClimatology(x_2d=x_2d, y_2d=y_2d, fclim_2d=fclim_2d, n=n, valid=valid,
                          rs=rs, fr=frs, xr=xrs, yr=yrs)


#: Record filters of ``ffp_climatology_from_data``.
FFP_RECORDS = ('all', 'daytime', 'nighttime', 'unstable', 'stable')

#: Half-width of a square domain per metre of ``zm``, a starting point for the domain
#: of a climatology: the common rule of thumb of a fetch of 100 times the measurement
#: height. Stable records can reach farther. ``ffp_climatology`` then warns that a
#: contour line is missing, and the domain must grow.
FFP_DOMAIN_PER_ZM = 100


@dataclass(frozen=True)
class FFPDataClimatology:
    """Footprint climatology of a dataset (``ffp_climatology_from_data``).

    Attributes:
        climatology: The ``FFPClimatology``.
        n_records: Number of records in the date range that passed the record
            filter, the records that went into ``ffp_climatology``. Its ``n`` counts
            those with a valid footprint.
        blh: Estimated boundary-layer height (m) of all records of the date range,
            before the record filter, as the Series ``BLH``. None if ``h`` was given.
    """
    climatology: FFPClimatology
    n_records: int
    blh: object = field(default=None, repr=False)


def ffp_climatology_from_data(df, zm: float, ustar: str, ol: str, sigmav: str,
                              wind_dir: str, *, umean: str = None, z0: float = None,
                              sigmav_is_variance: bool = False, h=None, blh: dict = None,
                              lat: float = None, lon: float = None, utc_offset=None,
                              start=None, end=None, records: str = 'all', domain=None,
                              dx: float = None, nx: int = None, rs=DEFAULT_RS,
                              rslayer: bool = False, smooth_data: bool = True,
                              crop: bool = False, n_jobs: int = -1,
                              verbose: int | bool | None = None) -> FFPDataClimatology:
    """Footprint climatology of the records of a DataFrame (Kljun et al. 2015).

    The whole workflow from data columns to ``ffp_climatology``, in this order:

    1. Select the date range (``start`` to ``end``, whole days included).
    2. Take the boundary-layer height ``h`` as a constant, from a column, or estimate
       it with ``boundary_layer_height`` (``blh``) from all records of the date range.
       The growth of the convective boundary layer needs the records of the whole
       day, so the estimate comes before the record filter.
    3. Keep the records of ``records``: all, daytime or nighttime (potential radiation
       above 0 or not, needs the site), unstable (``L < 0``) or stable (``L > 0``).
    4. Take the square root of ``sigmav`` if the column is its variance.
    5. Run ``ffp_climatology``, which skips records with missing or invalid input.

    The flux footprint tab of the GUI runs this function, and its **Copy Python**
    snippet (``ffp_climatology_to_code``) calls it.

    Please cite the paper of the model when you use it: Kljun et al. (2015), see
    References.

    Args:
        df: DataFrame with the columns below. A DatetimeIndex is needed for the date
            range, the h estimate and the daytime and nighttime records.
        zm: Measurement height above displacement height, z - d (m).
        ustar: Column of the friction velocity (m s-1).
        ol: Column of the Obukhov length (m).
        sigmav: Column of the standard deviation of the lateral wind velocity
            (m s-1), or of its variance with ``sigmav_is_variance``.
        wind_dir: Column of the wind direction (degrees).
        umean: Column of the mean wind speed (m s-1). Either ``umean`` or ``z0``.
        z0: Roughness length (m), one value for all records.
        sigmav_is_variance: The ``sigmav`` column is the variance (EddyPro ``v_var``).
        h: Boundary-layer height, a number (m) for all records or a column name.
            Ignored with ``blh``.
        blh: Estimate the boundary-layer height with ``boundary_layer_height``: dict
            with the columns ``heat_flux`` and ``ta``, optionally ``pa`` (column or
            None) and ``gamma``. Needs ``lat``, ``lon`` and ``utc_offset``.
        lat: Latitude of the site (degrees north).
        lon: Longitude of the site (degrees east).
        utc_offset: UTC offset of the timestamps (hours).
        start: First day of the date range (``'YYYY-MM-DD'``), None for open.
        end: Last day of the date range, included, None for open.
        records: Records used, one of ``FFP_RECORDS``: ``'all'``, ``'daytime'``,
            ``'nighttime'``, ``'unstable'`` or ``'stable'``.
        domain: Domain ``[xmin, xmax, ymin, ymax]`` (m), as in ``ffp_climatology``.
        dx: Cell size (m), as in ``ffp_climatology``.
        nx: Number of cells in x and y, as in ``ffp_climatology``.
        rs: Source-area fractions of the contour lines, as in ``ffp_climatology``.
        rslayer: Keep records with ``zm`` in the roughness sublayer.
        smooth_data: Smooth the climatology twice with a 3x3 kernel.
        crop: Crop the grid to the largest contour line.
        n_jobs: Number of worker processes, as in ``ffp_climatology``.
        verbose: Verbosity of progress lines and warnings.

    Returns:
        FFPDataClimatology

    Raises:
        ValueError: For an unknown ``records`` value, neither or both of ``z0`` and
            ``umean``, neither ``h`` nor ``blh``, a missing site where it is needed,
            no records in the date range or after the record filter, and the errors
            of ``ffp_climatology`` and ``boundary_layer_height``.

    Example:
        See ``examples/flux/lowres/flux_footprint.py``.

    References:
        Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple two-dimensional
        parameterisation for Flux Footprint Prediction (FFP). Geoscientific Model Development,
        8(11), 3695-3713. https://doi.org/10.5194/gmd-8-3695-2015
    """
    import pandas as pd

    if records not in FFP_RECORDS:
        raise ValueError(f"records must be one of {list(FFP_RECORDS)}.")
    if (z0 is None) == (umean is None):
        raise ValueError("Give either z0 or umean.")
    if blh is None and h is None:
        raise ValueError("Give h or blh.")
    needs_site = blh is not None or records in ('daytime', 'nighttime')
    if needs_site and None in (lat, lon, utc_offset):
        raise ValueError("lat, lon and utc_offset are needed for the boundary-layer "
                         "height and the day/night records.")
    if needs_site and not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("The boundary-layer height and the day/night records need a "
                         "DatetimeIndex.")
    site = dict(lat=lat, lon=lon, utc_offset=utc_offset)

    df = df.loc[start:end]
    if df.empty:
        raise ValueError("No records in the date range.")

    h_est = None
    if blh is not None:
        from diive.flux.lowres.boundarylayer import boundary_layer_height
        pa = blh.get('pa')
        h_est = boundary_layer_height(
            df[ustar], df[ol], df[blh['heat_flux']], df[blh['ta']],
            pa=df[pa] if pa else None, gamma=blh.get('gamma', 0.01), verbose=verbose,
            **site)['BLH']
        h = h_est
    elif isinstance(h, str):
        h = df[h]

    keep = None
    if records in ('daytime', 'nighttime'):
        from diive.variables.radiation import potrad
        pot = potrad(df.index, **site)
        keep = pot > 0 if records == 'daytime' else pot <= 0
    elif records == 'unstable':
        keep = df[ol] < 0
    elif records == 'stable':
        keep = df[ol] > 0
    if keep is not None:
        df = df[keep]
        if isinstance(h, pd.Series):
            h = h[keep]
    if df.empty:
        raise ValueError("No records of this kind in the date range.")

    sig = df[sigmav]
    if sigmav_is_variance:
        sig = np.sqrt(sig)
    clim = ffp_climatology(zm=zm, h=h, ol=df[ol], sigmav=sig, ustar=df[ustar],
                           wind_dir=df[wind_dir], z0=z0,
                           umean=None if umean is None else df[umean], domain=domain,
                           dx=dx, nx=nx, rs=rs, rslayer=rslayer, smooth_data=smooth_data,
                           crop=crop, n_jobs=n_jobs, verbose=verbose)
    return FFPDataClimatology(climatology=clim, n_records=len(df), blh=h_est)


#: Column names of the climatology inputs, tried in order: the FLUXNET-style output
#: of EddyPro and FLUXNET first, then the EddyPro full output. ``v_var`` is the
#: variance of the crosswind component, the model needs its square root. The
#: temperature and pressure of the EddyPro full output (``air_temperature`` in K,
#: ``air_pressure`` in Pa) are left out because ``boundary_layer_height`` needs degC
#: and kPa.
FFP_COLUMN_NAMES = {
    'ustar': ('USTAR', 'u*'),
    'ol': ('MO_LENGTH', 'L'),
    'sigmav': ('V_SIGMA', 'v_var'),
    'wind_dir': ('WD', 'wind_dir'),
    'umean': ('WS', 'wind_speed'),
    'h': ('BLH', 'h'),
    'heat_flux': ('H', 'H_F_MDS', 'H_F'),
    'ta': ('TA_EP', 'TA', 'TA_F', 'TA_F_MDS'),
    'pa': ('PA_EP', 'PA', 'PA_F'),
}


def ffp_input_columns(columns) -> dict:
    """Guess the input columns of the footprint climatology from their names.

    Matches the names in ``FFP_COLUMN_NAMES`` exactly, then ignoring case for names
    longer than two characters (so a BLH column ``h`` is not taken for ``H``, ``l`` for
    ``L`` or ``ws`` for ``WS``). Used to seed column pickers, for example in the GUI.

    Args:
        columns: Column names of the data.

    Returns:
        Dict with the keys of ``FFP_COLUMN_NAMES`` and the column found for each
        (``''`` if none), plus ``'sigmav_is_variance'``: True if the ``sigmav``
        column is ``v_var``, the variance.
    """
    cols = [str(c) for c in columns]
    lower = {c.lower(): c for c in reversed(cols)}  # the first of equal names wins
    out = {}
    for key, names in FFP_COLUMN_NAMES.items():
        found = next((n for n in names if n in cols), '')
        if not found:
            found = next((lower[n.lower()] for n in names
                          if len(n) > 2 and n.lower() in lower), '')
        out[key] = found
    out['sigmav_is_variance'] = out['sigmav'].lower() == 'v_var'
    return out


def _upwind_slices(theta_sorted, wind_dir_rad):
    """Slices of the angle-sorted cells within 90 degrees of the wind direction.

    Outside them the reference gets xstar <= 0 and adds nothing. The margin covers
    rounding at the edges.
    """
    halfwidth = np.pi / 2 + 1e-6
    slices = []
    for shift in (-2 * np.pi, 0., 2 * np.pi):
        lo = max(wind_dir_rad - halfwidth + shift, -np.pi)
        hi = min(wind_dir_rad + halfwidth + shift, np.pi)
        if lo > hi:
            continue
        start = int(np.searchsorted(theta_sorted, lo, side='left'))
        end = int(np.searchsorted(theta_sorted, hi, side='right'))
        if start < end:
            slices.append((start, end))
    return slices


def _check_inputs(ustar, sigmav, h, ol, wind_dir, zm, z0, umean, rslayer, verbose,
                  wind_dir_required):
    """Raise ValueError for missing input or input outside the model's range."""
    required = [zm, h, ol, sigmav, ustar] + ([wind_dir] if wind_dir_required else [])
    if any(v is None or np.isnan(v) for v in required):
        raise ValueError("zm, h, ol, sigmav and ustar are required.")
    if wind_dir is not None and np.isnan(wind_dir):
        raise ValueError("wind_dir is missing.")
    if (z0 is None or np.isnan(z0)) and (umean is None or np.isnan(umean)):
        raise ValueError("Either z0 or umean is needed.")
    # An infinite h or ol is a valid limit, these give NaN or zero footprints
    for name, v in (('zm', zm), ('z0', z0), ('umean', umean), ('sigmav', sigmav),
                    ('ustar', ustar)):
        if v is not None and np.isinf(v):
            raise ValueError(f"{name} must be finite.")
    if zm <= 0.:
        raise ValueError("zm (measurement height) must be larger than zero.")
    if z0 is not None and z0 <= 0.:
        raise ValueError("z0 (roughness length) must be larger than zero.")
    if umean is not None and umean <= 0.:
        raise ValueError("umean (mean wind speed) must be larger than zero.")
    if h <= 10.:
        raise ValueError("h (boundary-layer height) must be larger than 10 m.")
    if zm >= h:  # the reference accepts zm = h, which gives a zero footprint
        raise ValueError("zm (measurement height) must be smaller than h (boundary-layer height).")
    if z0 is not None and zm <= 12.5 * z0:
        if not rslayer:
            raise ValueError("zm (measurement height) must be above the roughness sublayer "
                             "(12.5 * z0), or set rslayer=True.")
        warn("zm (measurement height) lies in the roughness sublayer (12.5 * z0), "
             "the footprint is only a rough estimate.", verbose=verbose)
    if ol == 0:
        raise ValueError("ol (Obukhov length) must not be zero.")
    if float(zm) / ol <= -15.5:
        raise ValueError("zm / ol must be larger than -15.5.")
    if sigmav <= 0:
        raise ValueError("sigmav must be larger than zero.")
    if ustar <= 0.1:
        raise ValueError("ustar must be larger than 0.1 m s-1.")
    if wind_dir is not None and (wind_dir > 360 or wind_dir < 0):
        raise ValueError("wind_dir must be between 0 and 360.")


def _normalize_rs(rs, verbose):
    """Source-area fractions as an ascending list, at most 0.9."""
    if rs is None:
        return None
    if isinstance(rs, numbers.Number):
        if 0.9 < rs <= 1 or 90 < rs <= 100:
            rs = 0.9
        rs = [rs]
    rs = list(rs)
    if not rs or not all(np.isfinite(r) and r > 0 for r in rs):
        raise ValueError("rs must hold source areas above 0 (fractions or percent), "
                         "or be None for no contour lines.")
    # Percent only if a value is above 1: a list of fractions may hold 1.0 (100 %),
    # which the reference took as a list in percent and divided every value by 100
    if np.max(rs) > 1:
        rs = [r / 100. for r in rs]
    if np.max(rs) > 0.9:
        warn("rs values above 90 % were dropped.", verbose=verbose)
        rs = [r for r in rs if r <= 0.9]
    return list(np.sort(rs)) or None


def _per_record(values, ts_len, name):
    """One value per record, from a single value or a sequence."""
    if len(values) == 1:
        return np.full(ts_len, values[0])
    if len(values) != ts_len:
        raise ValueError(f"{name} must be a single value or have one value per record.")
    return values


def _skip_reason(reasons: Counter, n_skipped: int) -> str:
    """The most common reason why records were skipped, as a sentence."""
    if not reasons:
        return "No records were given."
    reason, count = reasons.most_common(1)[0]
    return f"Most common reason ({count} of {n_skipped} records): {reason}"


def _cell_count(n, name):
    """Number of cells as int (whole floats too), None stays None."""
    if n is None:
        return None
    if not (isinstance(n, numbers.Integral)
            or (isinstance(n, numbers.Real) and float(n).is_integer())) or n < 1:
        raise ValueError(f"{name} must be a whole number of cells, at least 1.")
    return int(n)


def _cell_size(d, name):
    """Cell size as given, None stays None."""
    if d is None:
        return None
    if not isinstance(d, numbers.Real) or not np.isfinite(d) or d <= 0:
        raise ValueError(f"{name} must be a cell size above 0.")
    return d


def _grid_spacing(lo, hi, n, d):
    """Spacing of the n cells of the grid from lo to hi, d if d divides the range (L473)."""
    return d if n * d == hi - lo else (hi - lo) / n


def _resolve_domain(domain, dx, dy, nx, ny):
    """Domain bounds, cell sizes and cell counts, with the reference's precedence."""
    dx, dy = _cell_size(dx, 'dx'), _cell_size(dy, 'dy')
    nx, ny = _cell_count(nx, 'nx'), _cell_count(ny, 'ny')
    if dx is not None and dy is None:
        dy = dx
    if dy is not None and dx is None:
        dx = dy
    if nx is not None and ny is None:
        ny = nx
    if ny is not None and nx is None:
        nx = ny
    if domain is not None:
        domain = list(domain)
        if len(domain) != 4:
            raise ValueError("domain must be [xmin, xmax, ymin, ymax].")
        if not np.all(np.isfinite(np.asarray(domain, dtype=float))) \
                or not (domain[0] < domain[1] and domain[2] < domain[3]):
            raise ValueError("domain must be finite [xmin, xmax, ymin, ymax] with "
                             "xmin < xmax and ymin < ymax.")

    if dx is None and nx is None and domain is None:
        domain = [-1000., 1000., -1000., 1000.]
        dx = dy = 2.
        nx = ny = 1000
    elif domain is not None:
        if dx is not None:
            nx = int((domain[1] - domain[0]) / dx)
            ny = int((domain[3] - domain[2]) / dy)
            if nx < 1 or ny < 1:
                raise ValueError("dx and dy must not be larger than the domain.")
            # The contour levels need the spacing of the grid that linspace builds
            dx = _grid_spacing(domain[0], domain[1], nx, dx)
            dy = _grid_spacing(domain[2], domain[3], ny, dy)
        else:
            if nx is None:
                nx = ny = 1000
            dx = (domain[1] - domain[0]) / float(nx)
            dy = (domain[3] - domain[2]) / float(ny)
    elif dx is not None and nx is not None:
        domain = [-nx * dx / 2, nx * dx / 2, -ny * dy / 2, ny * dy / 2]
    elif dx is not None:
        domain = [-1000, 1000, -1000, 1000]
        nx = int((domain[1] - domain[0]) / dx)
        ny = int((domain[3] - domain[2]) / dy)
        if nx < 1 or ny < 1:
            raise ValueError("dx and dy must not be larger than the domain.")
        dx = _grid_spacing(domain[0], domain[1], nx, dx)
        dy = _grid_spacing(domain[2], domain[3], ny, dy)
    else:
        domain = [-1000, 1000, -1000, 1000]
        dx = (domain[1] - domain[0]) / float(nx)
        dy = (domain[3] - domain[2]) / float(ny)  # the reference divides by nx here
    return (*domain, dx, dy, nx, ny)


def _contour_levels(f, dx, dy, rs):
    """Footprint value at which the cumulative footprint, from the peak down, reaches r."""
    sf = np.sort(f, axis=None)[::-1]
    msf = ma.masked_array(sf, mask=(np.isnan(sf) | np.isinf(sf)))
    csf = msf.cumsum().filled(np.nan) * dx * dy
    return [sf[np.nanargmin(np.abs(csf - r))] for r in rs]


def _contour_vertices(x, y, f, levels):
    """First contour line of f at each level, (None, None) where it reaches the grid edge."""
    import contourpy
    # The settings of matplotlib.pyplot.contour (default rcParams)
    gen = contourpy.contour_generator(x, y, ma.masked_invalid(f, copy=False), name='mpl2014',
                                      corner_mask=True, line_type=contourpy.LineType.SeparateCode)
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    out = []
    for lev in levels:
        lines, _ = gen.lines(lev)
        segs = lines[0] if lines else None
        if segs is None or xmin >= segs[:, 0].min() or segs[:, 0].max() >= xmax or                 ymin >= segs[:, 1].min() or segs[:, 1].max() >= ymax:
            out.append((None, None))
        else:
            out.append((segs[:, 0], segs[:, 1]))
    return out


def _contours(x_2d, y_2d, f_2d, dx, dy, rs):
    """Contour values and vertices of the source areas rs."""
    frs = _contour_levels(f_2d, dx, dy, rs)
    vertices = _contour_vertices(x_2d, y_2d, f_2d, frs)
    frs = [None if xr is None else fr for fr, (xr, _) in zip(frs, vertices)]
    return frs, [v[0] for v in vertices], [v[1] for v in vertices]


def _crop_contour(x_2d, y_2d, f_2d, dx, dy, rs, xrs, yrs):
    """Vertices of the contour to crop to: the largest r inside the grid, else None."""
    if rs is None:
        return _contour_vertices(x_2d, y_2d, f_2d, _contour_levels(f_2d, dx, dy, [0.8]))[0]
    inside = [i for i, xr in enumerate(xrs) if xr is not None]
    if not inside:
        return None, None
    return xrs[inside[-1]], yrs[inside[-1]]


def _crop_range(coords, vertices, n):
    """Indices of coords within the floored/ceiled vertex range, plus one on each side."""
    lo, hi = np.floor(np.min(vertices)), np.ceil(np.max(vertices))
    idx = np.where((coords >= lo) & (coords <= hi))[0]
    idx = np.concatenate(([idx[0] - 1], idx, [idx[-1] + 1]))
    return idx[(idx >= 0) & (idx <= n - 1)]


def _rotate(x, y, wind_dir_rad):
    """Rotate along-wind coordinates into the wind direction (radians, clockwise from north)."""
    dist = np.sqrt(x ** 2 + y ** 2)
    angle = np.arctan2(y, x)
    return dist * np.sin(wind_dir_rad - angle), dist * np.cos(wind_dir_rad - angle)
