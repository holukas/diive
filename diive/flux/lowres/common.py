"""
COMMON: FLUX VARIABLE NOMENCLATURE AND HELPERS
===============================================

Mapping of flux variable names and base variable detection helpers.

Part of the diive library: https://github.com/holukas/diive
"""

from diive.core.utils.console import info

# Names of flux variables and their base variable in EddyPro,
# names are different depending on output file (_full_output_ or _fluxnet_)
fluxbasevars_fluxnetfile = {
    'FC': 'CO2',
    'FH2O': 'H2O',
    'LE': 'H2O',
    'ET': 'H2O',
    'H': 'T_SONIC',
    'FN2O': 'N2O',
    'FCH4': 'CH4',
}

fluxbasevars_fulloutputfile = {
    'co2_flux': 'co2',
    'h2o_flux': 'h2o',
    'LE': 'h2o',
    'ET': 'h2o',
    'H': 'sonic_temperature',
    'n2o_flux': 'n2o',
    'ch4_flux': 'ch4',
}


def is_co2_flux(fluxcol: str) -> bool:
    """True if ``fluxcol`` is a CO2 flux (EddyPro names ``FC``, ``co2_flux``) or not a known
    name. False for the other EddyPro fluxes, for example ``LE``, ``H`` and ``FCH4``."""
    base = fluxbasevars_fluxnetfile.get(fluxcol) or fluxbasevars_fulloutputfile.get(fluxcol)
    return base is None or base.lower() == 'co2'


def is_energy_flux(fluxbasevar: str) -> bool:
    """True if ``fluxbasevar`` (see :func:`detect_fluxbasevar`) is the base variable of a flux
    without a u* threshold: the water and heat fluxes (``LE``, ``ET``, ``FH2O``, ``H``)."""
    return str(fluxbasevar).lower() in ('h2o', 't_sonic', 'sonic_temperature')


def detect_fluxbasevar(fluxcol: str) -> str:
    """
    Detect name of base variable that was used to calculate the respective flux.

    Maps flux variable names (e.g., 'FC', 'LE', 'H') to their base gas/variable
    names (e.g., 'CO2', 'H2O', 'T_SONIC').

    Args:
        fluxcol (str): Name of the flux column (e.g., 'FC', 'FH2O', 'LE', 'H', 'FN2O', 'FCH4').

    Returns:
        str: The base variable name (e.g., 'CO2', 'H2O', 'T_SONIC').

    Raises:
        KeyError: If the flux variable name is not found in the mapping.

    See Also:
        analyze_highest_quality_flux : Filter highest-quality flux data using Hampel filter.

    Example:
        See `examples/flux/lowres/flux_common.py` for examples of flux variable
        detection and nomenclature mapping.
    """
    fluxbasevar = fluxbasevars_fluxnetfile.get(fluxcol)
    if not fluxbasevar:
        from diive.core.utils.names import did_you_mean
        raise KeyError(f"No base variable for the flux {fluxcol!r}. "
                       f"{did_you_mean(fluxcol, fluxbasevars_fluxnetfile)}")
    info(f"Detected base variable {fluxbasevar} for {fluxcol}. "
         f"({fluxbasevar} was used to calculate {fluxcol}.)")
    return fluxbasevar
