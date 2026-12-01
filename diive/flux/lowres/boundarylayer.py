"""
BOUNDARYLAYER: BOUNDARY-LAYER HEIGHT FOR THE FLUX FOOTPRINT
===========================================================

Estimate of the boundary-layer height from flux tower data, after Appendix B of Kljun et al. (2015).

Part of the diive library: https://github.com/holukas/diive

The flux footprint model of Kljun et al. (2015) needs the boundary-layer height ``h``,
which towers rarely measure. Appendix B of the paper suggests diagnostic formulas for
stable and neutral conditions and a growth model for the convective boundary layer.
Equation numbers (B1, B2, B4, B5) refer to that appendix.

References:
    Batchvarova, E., & Gryning, S.-E. (1991). Applied model for the growth of the
    daytime mixed layer. Boundary-Layer Meteorology, 56(3), 261-274.
    https://doi.org/10.1007/BF00120423

    Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple
    two-dimensional parameterisation for Flux Footprint Prediction (FFP). Geoscientific
    Model Development, 8(11), 3695-3713. https://doi.org/10.5194/gmd-8-3695-2015

    Nieuwstadt, F. T. M. (1981). The steady-state height and resistance laws of the
    nocturnal boundary layer: Theory compared with Cabauw observations. Boundary-Layer
    Meteorology, 20(1), 3-17. https://doi.org/10.1007/BF00119920
"""

import math

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from scipy.optimize import brentq

from diive.core.utils.console import info, warn

K = 0.4  # von Karman constant, as in Kljun et al. (2015)
G = 9.81  # Acceleration due to gravity (m s-2)
OMEGA = 7.2921e-5  # Angular velocity of the Earth's rotation (rad s-1)
R_DRY = 287.05  # Gas constant of dry air (J kg-1 K-1)
CP_DRY = 1005.  # Specific heat of dry air at constant pressure (J kg-1 K-1)

# Constants of the mixed-layer growth model of Batchvarova and Gryning (1991)
A = 0.2
B = 2.5
C = 8.

METHOD_STABLE = 'stable'
METHOD_NEUTRAL = 'neutral'
METHOD_CONVECTIVE = 'convective'
METHOD_MISSING = 'missing'


def coriolis_parameter(lat):
    """Coriolis parameter ``f = 2 Omega sin(lat)`` (s-1).

    Args:
        lat: Latitude (degrees north, negative in the southern hemisphere).

    Returns:
        Coriolis parameter (s-1), negative in the southern hemisphere.
    """
    return 2. * OMEGA * np.sin(np.radians(lat))


def blh_stable(ustar, ol, f):
    """Boundary-layer height under stable and neutral conditions, Eq. B1.

    Interpolation formula of Nieuwstadt (1981),
    ``h = L / 3.8 * (-1 + sqrt(1 + 2.28 ustar / (f L)))``, written as
    ``h = 0.6 ustar / |f| / (1 + sqrt(1 + 2.28 ustar / (|f| L)))``. The second form is
    the same value without the cancellation of the first one when ``L`` is large.
    ``|f|`` makes it work in the southern hemisphere. For large ``L`` it tends to the
    neutral limit (Eq. B2, ``0.3 ustar / |f|``), for small ``L`` to the strongly stable
    limit (Eq. B4, ``0.397 sqrt(ustar L / |f|)``).

    Args:
        ustar: Friction velocity (m s-1).
        ol: Obukhov length (m). Defined for ``L > 0``, including ``inf``.
        f: Coriolis parameter (s-1).

    Returns:
        Boundary-layer height (m), NaN where ``L <= 0``.
    """
    ustar = np.asarray(ustar, dtype=float)
    ol = np.asarray(ol, dtype=float)
    f = np.abs(np.asarray(f, dtype=float))
    with np.errstate(divide='ignore', invalid='ignore'):
        h = 0.6 * ustar / f / (1. + np.sqrt(1. + 2.28 * ustar / (f * ol)))
    return np.where(ol > 0, h, np.nan)


def blh_neutral(ustar, f, c_n: float = 0.3):
    """Boundary-layer height under neutral conditions, Eq. B2.

    ``h = c_n ustar / |f|``, with ``c_n = 0.3`` (Hanna and Chang 1993, after Tennekes
    1973), the limit of Eq. B1 for large ``L``.

    Args:
        ustar: Friction velocity (m s-1).
        f: Coriolis parameter (s-1).
        c_n: Constant.

    Returns:
        Boundary-layer height (m).
    """
    return c_n * np.asarray(ustar, dtype=float) / np.abs(np.asarray(f, dtype=float))


def blh_strongly_stable(ustar, ol, f, c_s: float = 0.4):
    """Boundary-layer height under strongly stable conditions, Eq. B4.

    ``h = c_s sqrt(ustar L / |f|)`` (Zilitinkevich 1972), the limit of Eq. B1 for small
    ``L``, where ``c_s`` is ``0.6 / sqrt(2.28) = 0.397``. Zilitinkevich and Mironov
    (1996) assign it to ``ustar / (|f| L)`` between about 4 and 100.

    Args:
        ustar: Friction velocity (m s-1).
        ol: Obukhov length (m), above 0.
        f: Coriolis parameter (s-1).
        c_s: Constant.

    Returns:
        Boundary-layer height (m).
    """
    return c_s * np.sqrt(np.asarray(ustar, dtype=float) * np.asarray(ol, dtype=float)
                         / np.abs(np.asarray(f, dtype=float)))


def blh_growth_rate(h, wt, ustar, ol, ta, gamma: float = 0.01):
    """Growth rate of the convective boundary layer, Eq. B5.

    Slab model of Batchvarova and Gryning (1991)::

        dh/dt = wt / gamma * [h**2 / ((1 + 2A) h - 2 B k L)
                              + C ustar**2 T / (gamma g ((1 + A) h - B k L))]**-1

    with ``A = 0.2``, ``B = 2.5``, ``C = 8`` and ``k = 0.4``.

    Args:
        h: Boundary-layer height (m).
        wt: Kinematic sensible heat flux at the surface (K m s-1).
        ustar: Friction velocity (m s-1).
        ol: Obukhov length (m), below 0.
        ta: Air temperature (degC).
        gamma: Gradient of potential temperature above the boundary layer (K m-1).

    Returns:
        Growth rate (m s-1).
    """
    ta_k = np.asarray(ta, dtype=float) + 273.15
    thermal = h ** 2 / ((1 + 2 * A) * h - 2 * B * K * ol)
    mechanical = C * ustar ** 2 * ta_k / (gamma * G * ((1 + A) * h - B * K * ol))
    return wt / gamma / (thermal + mechanical)


def _phi(u: float) -> float:
    """``u**2 / 2 - u + log(1 + u)``, by its series for small ``u``.

    The direct form loses all digits for small ``u`` (near-neutral records, where
    ``u = (1 + 2A) h / (-2 B k L)`` is small).
    """
    if u >= 0.1:
        return 0.5 * u * u - u + math.log1p(u)
    # Series sum((-1)**(n + 1) u**n / n, n >= 3), converged to double precision
    total = 0.
    term = u * u
    for n in range(3, 25):
        term *= -u
        total -= term / n
    return total


def blh_convective_growth(h0: float, dt: float, wt: float, ustar: float, ol: float,
                          ta: float, gamma: float = 0.01) -> float:
    """Boundary-layer height after ``dt`` seconds of growth after Eq. B5.

    The forcing (``wt``, ``ustar``, ``L``, ``ta``) is constant over ``dt``. Then B5 can
    be integrated in closed form, ``t(h)`` is::

        gamma / wt * [b**2 / a**3 * phi(a h / b) + c / d * log(d h + e)]

    with ``a = 1 + 2A``, ``b = -2 B k L``, ``d = 1 + A``, ``e = -B k L``,
    ``c = C ustar**2 T / (gamma g)`` and ``phi(u) = u**2 / 2 - u + log(1 + u)``. The
    function solves ``t(h) - t(h0) = dt`` for ``h``. This is exact for any time step,
    unlike a forward step ``h(t + dt) = h(t) + dh/dt dt``, which overshoots on 30-min
    records when ``h`` is small.

    Args:
        h0: Boundary-layer height at the start (m), above 0.
        dt: Time step (s).
        wt: Kinematic sensible heat flux at the surface (K m s-1). The boundary layer
            does not grow for ``wt <= 0``, and ``h0`` is returned.
        ustar: Friction velocity (m s-1).
        ol: Obukhov length (m), below 0 and finite.
        ta: Air temperature (degC).
        gamma: Gradient of potential temperature above the boundary layer (K m-1).

    Returns:
        Boundary-layer height after ``dt`` (m).
    """
    if not (h0 > 0 and ol < 0 and math.isfinite(ol)):
        raise ValueError("Eq. B5 needs h0 > 0 and a finite Obukhov length below 0.")
    if wt <= 0 or dt <= 0:
        return float(h0)
    a = 1 + 2 * A
    b = -2 * B * K * ol
    d = 1 + A
    e = -B * K * ol
    c = C * ustar ** 2 * (ta + 273.15) / (gamma * G)
    target = wt * dt / gamma
    scale = b * b / a ** 3
    phi0 = _phi(a * h0 / b)

    def excess(h):
        return (scale * (_phi(a * h / b) - phi0)
                + c / d * math.log1p(d * (h - h0) / (d * h0 + e)) - target)

    hi = 2 * h0 + 100.
    while excess(hi) <= 0:
        hi *= 2
    return brentq(excess, h0, hi, xtol=1e-9, rtol=1e-14)


def _values(x, index, name: str) -> np.ndarray:
    """Float array of ``x`` (Series on ``index`` or scalar) with one value per record."""
    if isinstance(x, Series):
        if not x.index.equals(index):
            raise ValueError(f"{name} must have the same index as ustar.")
        return x.to_numpy(dtype=float)
    return np.full(len(index), float(x))


def boundary_layer_height(ustar: Series, ol: Series, heat_flux: Series, ta, *,
                          lat: float, lon: float, utc_offset: int, pa=None,
                          gamma: float = 0.01,
                          verbose: int | bool | None = None) -> DataFrame:
    """Boundary-layer height of each record after Appendix B of Kljun et al. (2015).

    The footprint model (``ffp_footprint``, ``ffp_climatology``) needs the
    boundary-layer height ``h``. Use measured or modelled values (lidar, radio
    sounding, weather model) where available. Without them, this function estimates
    ``h`` from the tower data as Appendix B of Kljun et al. (2015) suggests:

    - Stable records (``L > 0``): Eq. B1 of Nieuwstadt (1981), which covers neutral
      conditions (large ``L``, Eq. B2) and strongly stable conditions (small ``L``,
      Eq. B4). Method ``'stable'``.
    - Convective records: the mixed layer grows during the day after Eq. B5, the slab
      model of Batchvarova and Gryning (1991). Method ``'convective'``.
    - Unstable records (``L < 0``) outside the daily growth, e.g. at night: Eq. B1 is
      not defined for ``L < 0``, so they get the neutral height of Eq. B2. Method
      ``'neutral'``. The paper gives no height for them. They do not start the
      growth of the next day.
    - Records with missing or invalid input (``ustar <= 0``, ``L = 0``) get NaN.
      Method ``'missing'``.

    Daily growth. Each calendar day, the growth starts at the first record in daylight
    (``potrad`` above 0) with ``heat_flux > 0`` and ``L < 0``. Kljun et al. (2015) start
    it at sunrise, before the heat flux first becomes positive, from a height
    diagnosed with Eq. B1 to B4. A record with ``L < 0`` already has a positive heat
    flux, so the initial height is the last stable height (Eq. B1, ``L > 0``, which
    includes the neutral limit B2 for large ``L``) before the start, usually that of
    the last night record. Without one it is Eq. B2 of the first record. From there
    B5 runs record by record until the last daylight record of the day. In each record
    the forcing is constant, and B5 is integrated over the record in closed form
    (``blh_convective_growth``), so the result does not depend on the time step
    (30 min, 1 h). Each record covers the time step of the data, the smallest step
    between its timestamps, so a missing timestamp adds no growth. Data with mixed
    time resolutions are not supported (all records get the finest step). The output
    is the height in the middle of the record, as diive timestamps mark the middle of
    the record. Within the growth period:

    - A stable record (``L > 0``, e.g. a cloudy half-hour or late afternoon) gets Eq.
      B1. The mixed layer keeps its height and grows again in the next convective
      record.
    - A record with ``L < 0`` and ``heat_flux <= 0``, or with ``L = -inf`` (neutral),
      keeps the height of the previous record. The mixed layer does not shrink.
    - A record with ``L < 0`` and a missing ``heat_flux``, ``ustar`` or ``ta`` gets NaN
      and adds no growth, as does a missing timestamp. Gaps in the morning therefore
      make the later heights too low. Gap-fill these inputs first.

    The calendar day ends the growth also at high latitudes in polar day, where the sun
    does not set. There the growth starts again at the first positive heat flux after
    midnight.

    Choices and limits:

    - The heights are not limited. The footprint model needs ``h`` above 10 m and above
      ``zm`` and skips other records. Heights below 10 m come from Eq. B1 with a very
      small ``ustar`` and ``L``, where the footprint model is mostly out of range anyway
      (it needs ``ustar`` above 0.1 m s-1).
    - The Coriolis-based formulas give very large heights near the equator, where
      ``f`` goes to 0. Latitude 0 raises an error.
    - Kljun et al. (2015) note that Eq. B5 is quite sensitive to ``gamma``. The
      default 0.01 K m-1 is a typical mid-latitude value (Batchvarova and Gryning
      1991). A smaller ``gamma`` gives a higher convective boundary layer.
    - Eq. B2 assumes a neutral free atmosphere. Kljun et al. (2015) give Eq. B3 for
      other cases, which needs the stratification above the boundary layer and is not
      used here.

    The kinematic heat flux is ``heat_flux / (rho cp)``, with the density of dry air
    from ``ta`` and ``pa`` and ``cp = 1005 J kg-1 K-1``. The temperature in Eq. B5 is
    ``ta`` in K. Units are not checked.

    Args:
        ustar: Friction velocity (m s-1), Series with a DatetimeIndex (middle of the
            record, sorted, one UTC offset).
        ol: Obukhov length (m), negative when unstable, ``L = -ustar**3 T / (k g wt)``.
            Same index as ``ustar``.
        heat_flux: Sensible heat flux (W m-2), positive upwards. Same index as
            ``ustar``.
        ta: Air temperature (degC). Series with the same index as ``ustar``, or one
            value for all records.
        lat: Latitude of the site (degrees north).
        lon: Longitude of the site (degrees east), for the daylight records.
        utc_offset: UTC offset of the timestamps (hours), for the daylight records.
        pa: Air pressure (kPa). Series with the same index as ``ustar``, or one value
            for all records. Default 101.325 kPa.
        gamma: Gradient of potential temperature above the boundary layer (K m-1).
        verbose: Console output level.

    Returns:
        DataFrame on the index of ``ustar`` with the columns ``BLH`` (boundary-layer
        height, m) and ``BLH_METHOD`` (``'stable'``, ``'neutral'``, ``'convective'`` or
        ``'missing'``).

    Example:
        See ``examples/flux/lowres/flux_footprint.py``.
    """
    from diive.variables.radiation import potrad

    index = ustar.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("ustar needs a DatetimeIndex.")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("The timestamps must be sorted and unique.")
    if lat == 0 or not -90 <= lat <= 90:
        raise ValueError(f"Latitude {lat} is outside the range of the formulas "
                         f"(-90 to 90, not 0).")
    if gamma <= 0:
        raise ValueError("gamma must be above 0.")

    u = _values(ustar, index, 'ustar')
    ol_ = _values(ol, index, 'ol')
    hf = _values(heat_flux, index, 'heat_flux')
    t = _values(ta, index, 'ta')
    p = _values(101.325 if pa is None else pa, index, 'pa')
    f = float(coriolis_parameter(lat))

    with np.errstate(invalid='ignore'):
        base_ok = np.isfinite(u) & (u > 0) & ~np.isnan(ol_) & (ol_ != 0)
        wt = hf / (p * 1000. / (R_DRY * (t + 273.15)) * CP_DRY)
        grow_ok = base_ok & np.isfinite(wt) & np.isfinite(t)

    # Diagnostic heights, Eq. B1 for L > 0 and Eq. B2 for L < 0
    h = np.full(len(index), np.nan)
    method = np.full(len(index), METHOD_MISSING, dtype=object)
    stable = base_ok & (ol_ > 0)
    neutral = base_ok & (ol_ < 0)
    h[stable] = blh_stable(u[stable], ol_[stable], f)
    h[neutral] = blh_neutral(u[neutral], f)
    method[stable] = METHOD_STABLE
    method[neutral] = METHOD_NEUTRAL
    # The growth starts from the last stable height: a record with L < 0 has a
    # positive heat flux, and Kljun et al. (2015) start before it turns positive (L478)
    h_stable_last = Series(np.where(stable, h, np.nan)).ffill().to_numpy()

    if len(index) > 1:
        daylight = potrad(index, lat=lat, lon=lon, utc_offset=utc_offset).to_numpy() > 0
        # Each record covers the time step of the data, the smallest step between
        # timestamps. The median step grew each record by 60 min when many 30-min
        # timestamps were missing (L477).
        dt = (index[1:] - index[:-1]).total_seconds().min()
    else:
        daylight = np.zeros(1, dtype=bool)
        dt = 0.
    with np.errstate(invalid='ignore'):
        starts = daylight & grow_ok & (wt > 0) & (ol_ < 0)

    daylight_positions = np.flatnonzero(daylight)
    days = index.normalize()[daylight_positions]
    for in_day in np.split(daylight_positions, np.flatnonzero(days[1:] != days[:-1]) + 1):
        first = in_day[starts[in_day]]
        if not len(first):
            continue
        i0 = first[0]
        h_state = h_stable_last[i0 - 1] if i0 > 0 else np.nan
        if not h_state > 0:
            h_state = float(blh_neutral(u[i0], f))
        for i in in_day[in_day >= i0]:
            if stable[i]:
                continue
            if not neutral[i]:
                continue  # missing input, already NaN
            if not grow_ok[i]:
                h[i] = np.nan
                method[i] = METHOD_MISSING
                continue
            method[i] = METHOD_CONVECTIVE
            if np.isinf(ol_[i]):  # neutral, no growth
                h[i] = h_state
                continue
            args = (wt[i], u[i], ol_[i], t[i], gamma)
            h[i] = blh_convective_growth(h_state, dt / 2, *args)
            h_state = blh_convective_growth(h_state, dt, *args)

    out = DataFrame({'BLH': h, 'BLH_METHOD': method}, index=index)
    counts = out['BLH_METHOD'].value_counts()
    info(f"Boundary-layer height of {len(out)} records: "
         + ", ".join(f"{counts.get(m, 0)} {m}" for m in
                     (METHOD_CONVECTIVE, METHOD_STABLE, METHOD_NEUTRAL, METHOD_MISSING)),
         verbose=verbose)
    n_low = int((out['BLH'] <= 10).sum())
    if n_low:
        warn(f"{n_low} records have a boundary-layer height of 10 m or less, which the "
             f"footprint model skips.", verbose=verbose)
    return out
