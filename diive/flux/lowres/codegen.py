"""
FLUX.LOWRES.CODEGEN: RENDER LOW-RES FLUX CHOICES AS A RUNNABLE SCRIPT
=====================================================================

Turn the choices a caller makes (e.g. in the GUI's random-uncertainty tab) into
a self-contained, runnable diive snippet — so a point-and-click run stays
reproducible. Belongs in the library (not the GUI): it encodes the exact API
call shape and must stay correct as that API evolves; the GUI only calls it.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations


def randunc_to_code(fluxcol: str, fluxgapfilledcol: str, tacol: str, vpdcol: str,
                    swincol: str, *, vpd_in_kpa: bool = True,
                    df_var: str = "df", load_hint: str | None = None) -> str:
    """Render a ``RandomUncertaintyPAS20(...).run()`` snippet as a string.

    Mirrors what the GUI's random-uncertainty tab runs: the hierarchical 4-method
    PAS20 random-uncertainty estimate for a measured flux from its three
    similarity drivers (TA / VPD / SW_IN), emitting the ``{fluxcol}_RANDUNC``
    column.

    Args:
        fluxcol: measured flux to estimate the uncertainty for.
        fluxgapfilledcol: gap-filled flux (for the cumulative propagation).
        tacol: air-temperature similarity driver (deg C).
        vpdcol: vapour-pressure-deficit similarity driver.
        swincol: short-wave incoming radiation similarity driver (W m-2).
        vpd_in_kpa: whether ``vpdcol`` is in kPa (diive convention).
        df_var: variable name used for the input DataFrame.
        load_hint: if given, prepend ``df = <load_hint>`` so the snippet runs as-is.

    Returns:
        A runnable Python snippet as a string.
    """
    lines = ["import diive as dv", ""]
    if load_hint is not None:
        lines += [f"{df_var} = {load_hint}", ""]
    lines += [f"flux = {fluxcol!r}",
              "",
              "randunc = dv.flux.RandomUncertaintyPAS20(",
              f"    df={df_var},",
              "    fluxcol=flux,",
              f"    fluxgapfilledcol={fluxgapfilledcol!r},",
              f"    tacol={tacol!r},",
              f"    vpdcol={vpdcol!r},",
              f"    swincol={swincol!r},",
              f"    vpd_in_kpa={vpd_in_kpa!r},",
              ")",
              "randunc.run()",
              "",
              f"randunc_series = randunc.randunc_series  # {fluxcol}_RANDUNC",
              "randunc.report_method_summary()"]
    return "\n".join(lines) + "\n"


def jointunc_to_code(randunccol: str, scenario_lower_col: str, scenario_upper_col: str,
                     *, fluxgapfilledcol: str | None = None, divisor: float = 2.0,
                     df_var: str = "df", load_hint: str | None = None) -> str:
    """Render a ``JointUncertaintyPAS20(...).run()`` snippet as a string.

    Mirrors what the GUI's joint-uncertainty tab runs: combine a per-record
    random uncertainty with the scenario-ensemble (e.g. USTAR-threshold)
    percentile spread in quadrature, emitting the ``{base}_JOINTUNC`` column.

    Args:
        randunccol: per-record random uncertainty column (e.g. ``NEE_CUT_REF_RANDUNC``).
        scenario_lower_col: lower-percentile scenario flux (NEE 16th / LE-H 25th).
        scenario_upper_col: upper-percentile scenario flux (NEE 84th / LE-H 75th).
        fluxgapfilledcol: optional gap-filled flux for the cumulative propagation.
        divisor: percentile-range -> 1-sigma factor (2.0 for NEE 16/84,
            1.349 for the LE/H 25/75 IQR).
        df_var: variable name used for the input DataFrame.
        load_hint: if given, prepend ``df = <load_hint>`` so the snippet runs as-is.

    Returns:
        A runnable Python snippet as a string.
    """
    lines = ["import diive as dv", ""]
    if load_hint is not None:
        lines += [f"{df_var} = {load_hint}", ""]
    lines += ["jointunc = dv.flux.JointUncertaintyPAS20(",
              f"    df={df_var},",
              f"    randunccol={randunccol!r},",
              f"    scenario_lower_col={scenario_lower_col!r},",
              f"    scenario_upper_col={scenario_upper_col!r},",
              f"    fluxgapfilledcol={fluxgapfilledcol!r},",
              f"    divisor={divisor!r},",
              ")",
              "jointunc.run()",
              "",
              "jointunc_series = jointunc.jointunc_series  # {base}_JOINTUNC",
              "jointunc.report_summary()"]
    return "\n".join(lines) + "\n"


def ffp_footprint_to_code(zm: float, h: float, ol: float, sigmav: float, ustar: float,
                          *, z0: float | None = None, umean: float | None = None,
                          wind_dir: float | None = None, rs="default", rslayer: bool = False,
                          nx: int = 1000, crop: bool = False,
                          source_area: float = 0.8) -> str:
    """Render a ``ffp_footprint(...)`` snippet with its ``FootprintPlot`` as a string.

    Mirrors what the GUI's flux footprint tab runs: the footprint of one record
    (Kljun et al. 2015) and its map with the crosswind-integrated profile.
    Arguments that equal the defaults of ``ffp_footprint`` are left out.

    Args:
        zm: Measurement height above displacement height (m).
        h: Boundary-layer height (m).
        ol: Obukhov length (m).
        sigmav: Standard deviation of the lateral wind velocity (m s-1).
        ustar: Friction velocity (m s-1).
        z0: Roughness length (m), or None to use ``umean``.
        umean: Mean wind speed at ``zm`` (m s-1), used without ``z0``.
        wind_dir: Wind direction (degrees), or None for the along-wind frame.
        rs: Source-area fractions of the contour lines (a list or one value), None for
            no contour lines. ``"default"`` or the default fractions leave the argument
            out.
        rslayer: Allow ``zm`` in the roughness sublayer.
        nx: Number of grid elements.
        crop: Crop the grid to the largest contour line.
        source_area: Source area reported and highlighted in the plot (fraction).

    Returns:
        A runnable Python snippet as a string.

    Raises:
        ValueError: If a number other than ``h`` or ``ol`` is not finite.
    """
    args = [f"zm={_num(zm, 'zm')}", f"h={_num(h, 'h', True)}", f"ol={_num(ol, 'ol', True)}",
            f"sigmav={_num(sigmav, 'sigmav')}", f"ustar={_num(ustar, 'ustar')}"]
    if z0 is not None:
        args.append(f"z0={_num(z0, 'z0')}")
    else:
        args.append(f"umean={_num(umean, 'umean')}")
    if wind_dir is not None:
        args.append(f"wind_dir={_num(wind_dir, 'wind_dir')}")
    rs_arg = _rs_arg(rs)
    if rs_arg is not None:
        args.append(rs_arg)
    if rslayer:
        args.append("rslayer=True")
    if nx != 1000:
        args.append(f"nx={int(nx)!r}")
    if crop:
        args.append("crop=True")
    lines = ["import matplotlib.pyplot as plt",
             "",
             "import diive as dv",
             "",
             "# Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple",
             "# two-dimensional parameterisation for Flux Footprint Prediction (FFP).",
             "# Geoscientific Model Development, 8(11), 3695-3713.",
             "# https://doi.org/10.5194/gmd-8-3695-2015",
             "fp = dv.flux.ffp_footprint("]
    lines += [f"    {a}," for a in args]
    lines += [")",
              f"print(f\"Peak at {{fp.x_ci_max:.1f}} m\")",
              "",
              f"dv.plotting.FootprintPlot(fp, source_area={_num(source_area, 'source_area')})"
              ".plot()",
              "plt.show()"]
    return "\n".join(lines) + "\n"


def _num(value, name: str, allow_inf: bool = False) -> str:
    """A number as Python source: numpy scalars as plain floats (L476).

    ``allow_inf`` writes an infinite value as ``float('inf')``, for the inputs where the
    model takes it (``h``, ``ol``).
    """
    import math
    v = float(value)
    if allow_inf and math.isinf(v):
        return f"float({str(v)!r})"
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number for the snippet.")
    return repr(v)


def _rs_arg(rs) -> str | None:
    """The ``rs=`` argument, None for the default contours (``"default"`` or equal)."""
    from diive.flux.lowres.footprint import DEFAULT_RS
    if rs is None:
        return "rs=None"
    if isinstance(rs, str):
        return None
    if not hasattr(rs, '__iter__'):  # one value, as ffp_footprint takes it
        return f"rs={_num(rs, 'rs')}"
    rs = [float(_num(r, 'rs')) for r in rs]
    if len(rs) == len(DEFAULT_RS) and all(abs(a - b) < 1e-9 for a, b in zip(rs, DEFAULT_RS)):
        return None
    return f"rs={rs!r}"


def ffp_climatology_to_code(zm: float, ustar: str, ol: str, sigmav: str, wind_dir: str,
                            *, umean: str | None = None, z0: float | None = None,
                            sigmav_is_variance: bool = False, h: float | str | None = None,
                            blh: dict | None = None, lat: float | None = None,
                            lon: float | None = None, utc_offset: int | None = None,
                            start: str | None = None, end: str | None = None,
                            records: str = 'all', domain=None, nx: int | None = None,
                            rs="default", rslayer: bool = False, crop: bool = False,
                            n_jobs: int = -1, source_area: float = 0.8,
                            df_var: str = "df", load_hint: str | None = None) -> str:
    """Render a ``ffp_climatology_from_data(...)`` snippet as a string.

    Mirrors what the GUI's flux footprint tab runs in climatology mode, which calls
    the same function: select the date range and the records, optionally estimate
    the boundary-layer height with ``boundary_layer_height``, calculate the footprint
    climatology (Kljun et al. 2015) and plot it with ``FootprintPlot``. Arguments
    that equal the defaults of ``ffp_climatology_from_data`` are left out.

    Args:
        zm: Measurement height above displacement height (m).
        ustar: Column of the friction velocity (m s-1).
        ol: Column of the Obukhov length (m).
        sigmav: Column of the standard deviation of the lateral wind velocity
            (m s-1), or of its variance with ``sigmav_is_variance``.
        wind_dir: Column of the wind direction (degrees).
        umean: Column of the mean wind speed (m s-1), used without ``z0``.
        z0: Roughness length (m), one value for all records.
        sigmav_is_variance: The ``sigmav`` column is the variance.
        h: Boundary-layer height, a number (m) for all records or a column name.
            Ignored with ``blh``.
        blh: Estimate the boundary-layer height with ``boundary_layer_height``:
            dict with the columns ``heat_flux`` and ``ta``, optionally ``pa``
            (column or None) and ``gamma``. Needs ``lat``, ``lon`` and
            ``utc_offset``.
        lat: Latitude of the site (degrees north).
        lon: Longitude of the site (degrees east).
        utc_offset: UTC offset of the timestamps (hours).
        start: First day of the date range (``'YYYY-MM-DD'``), None for open.
        end: Last day of the date range, included, None for open.
        records: Records used, one of ``FFP_RECORDS`` of
            ``diive.flux.lowres.footprint``: ``'all'``, ``'daytime'`` or
            ``'nighttime'`` (potential radiation above 0 or not, needs the site),
            ``'unstable'`` (``L < 0``) or ``'stable'`` (``L > 0``).
        domain: Domain ``[xmin, xmax, ymin, ymax]`` (m), None for the default.
        nx: Number of cells in x and y, None for the default.
        rs: Source-area fractions of the contour lines, as in
            ``ffp_footprint_to_code``.
        rslayer: Keep records with ``zm`` in the roughness sublayer.
        crop: Crop the grid to the largest contour line.
        n_jobs: Number of worker processes, -1 (the default, left out) for all cores.
        source_area: Source area reported and highlighted in the plot (fraction).
        df_var: Variable name of the input DataFrame.
        load_hint: If given, prepend ``df = <load_hint>`` so the snippet runs as is.

    Returns:
        A runnable Python snippet as a string.

    Raises:
        ValueError: For an unknown ``records`` value, for neither or both of ``z0``
            and ``umean``, without ``h`` or ``blh``, without the site where it is
            needed, or for a number that is not finite.
    """
    from diive.flux.lowres.footprint import FFP_RECORDS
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

    d = df_var
    lines = ["import matplotlib.pyplot as plt",
             "",
             "import diive as dv",
             "",
             "# Kljun, N., Calanca, P., Rotach, M. W., & Schmid, H. P. (2015). A simple",
             "# two-dimensional parameterisation for Flux Footprint Prediction (FFP).",
             "# Geoscientific Model Development, 8(11), 3695-3713.",
             "# https://doi.org/10.5194/gmd-8-3695-2015"]
    if load_hint is not None:
        lines.append(f"{d} = {load_hint}")
    else:
        lines.append(f"# {d}: DataFrame with a DatetimeIndex and the columns below")

    args = [d, f"zm={_num(zm, 'zm')}", f"ustar={ustar!r}", f"ol={ol!r}",
            f"sigmav={sigmav!r}", f"wind_dir={wind_dir!r}"]
    args.append(f"z0={_num(z0, 'z0')}" if z0 is not None else f"umean={umean!r}")
    if sigmav_is_variance:
        args.append("sigmav_is_variance=True")
    if blh is not None:
        b = [f"heat_flux={blh['heat_flux']!r}", f"ta={blh['ta']!r}"]
        if blh.get('pa'):
            b.append(f"pa={blh['pa']!r}")
        gamma = float(blh.get('gamma', 0.01))
        if gamma != 0.01:
            b.append(f"gamma={_num(gamma, 'gamma')}")
        args.append(f"blh=dict({', '.join(b)})")
    elif isinstance(h, str):
        args.append(f"h={h!r}")
    else:
        args.append(f"h={_num(h, 'h')}")
    if needs_site:
        offset = float(utc_offset)
        args += [f"lat={_num(lat, 'lat')}", f"lon={_num(lon, 'lon')}",
                 f"utc_offset={int(offset) if offset.is_integer() else offset!r}"]
    if start is not None:
        args.append(f"start={str(start)!r}")
    if end is not None:
        args.append(f"end={str(end)!r}")
    if records != 'all':
        args.append(f"records={records!r}")
    if domain is not None:
        args.append(f"domain={[float(_num(v, 'domain')) for v in domain]!r}")
    if nx is not None:
        args.append(f"nx={int(nx)!r}")
    rs_arg = _rs_arg(rs)
    if rs_arg is not None:
        args.append(rs_arg)
    if rslayer:
        args.append("rslayer=True")
    if crop:
        args.append("crop=True")
    if n_jobs != -1:
        args.append(f"n_jobs={int(n_jobs)!r}")
    lines += ["", "res = dv.flux.ffp_climatology_from_data("]
    lines += [f"    {a}," for a in args]
    lines += [")",
              "clim = res.climatology",
              "print(f\"{clim.n} of {res.n_records} records in the climatology\")",
              "",
              f"dv.plotting.FootprintPlot(clim, source_area={_num(source_area, 'source_area')})"
              ".plot()",
              "plt.show()"]
    return "\n".join(lines) + "\n"
