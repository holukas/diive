"""
POSTPROCESSINGCHAIN.USTARSHARE: U* THRESHOLDS OF THE CO2 FLUX FOR CH4 AND N2O
=============================================================================

CH4 and N2O fluxes have no u* detection of their own: they use the u*
thresholds of the CO2 flux of the site. In a site file, a ``[flux.FCH4]`` or
``[flux.FN2O]`` table without its own thresholds takes them from ``[flux.FC]``
of the same run (``ustar_from`` of
:class:`~diive.flux.postprocessingchain.site.FluxSpec`).

If FC has given thresholds, the other flux gets the same ones when the site
file is read. If FC detects them, they are known only after Level 3.3 of FC.
Until then, the config of the other flux has NaN as thresholds, which the chain
refuses. ``diive fluxchain run`` runs Level 3.3 of FC first and then fills in
the detected thresholds (:func:`detected_thresholds`).

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from diive.flux.postprocessingchain.container import FluxConfig, UstarScenarios

#: The flux that gives the thresholds.
CO2_FLUX = 'FC'

#: ``ustar_*`` settings that a flux with the thresholds of the CO2 flux can have.
#: Another ``ustar_*`` key means that the table sets the thresholds itself.
_OWN_FIELDS = ('ustar_nighttime_only', 'ustar_swin_col', 'ustar_reference')


def uses_co2_thresholds(fluxcol: str, table: Mapping) -> bool:
    """True for the ``[flux.*]`` table of a CH4 or N2O flux that does not set
    u* thresholds itself."""
    from diive.flux.lowres.common import fluxbasevars_fluxnetfile
    return (fluxbasevars_fluxnetfile.get(fluxcol) in ('CH4', 'N2O')
            and not any(str(key).startswith('ustar_') and key not in _OWN_FIELDS
                        for key in table))


def with_co2_thresholds(config: FluxConfig, co2: FluxConfig) -> FluxConfig:
    """``config`` with the u* thresholds of the CO2 flux.

    Args:
        config: Config of the CH4 or N2O flux.
        co2: Config of the CO2 flux, after its preset.

    Returns:
        A new ``FluxConfig`` with the scenarios of the CO2 flux as given
        thresholds. The 40 percentiles for the REF are in it only if
        ``config`` selects a REF. If ``co2`` detects its thresholds, they are
        NaN (:func:`is_open`): use :func:`detected_thresholds` after Level 3.3.
    """
    values = {'ustar_detection_mode': 'constant', 'ustar_threshold_type': co2.ustar_threshold_type,
              'ustar_labels': None}
    if config.ustar_nighttime_only and not config.ustar_swin_col:
        values['ustar_swin_col'] = co2.ustar_swin_col or co2.ustar_bootstrap_swin_col
    if co2.ustar_detection_mode == 'constant' and co2.ustar_thresholds:
        thresholds = co2.ustar_thresholds
        if isinstance(thresholds, Mapping):
            if co2.ustar_reference and not config.ustar_reference:
                thresholds = _without_reference(thresholds)
        else:
            thresholds, values['ustar_labels'] = list(thresholds), co2.ustar_labels
    else:
        thresholds = _unknown(config, co2)
    return dataclasses.replace(config, ustar_thresholds=thresholds, **values)


def is_open(config: FluxConfig) -> bool:
    """True if the thresholds of the CO2 flux are not known yet."""
    return any(isinstance(v, float) and math.isnan(v) for v in _values(config.ustar_thresholds))


def for_checks(config: FluxConfig) -> FluxConfig:
    """``config`` with a valid number for each threshold that is not known yet,
    so that ``prepare_chain`` can check all other settings. Do not run it."""
    if not is_open(config):
        return config
    return dataclasses.replace(config, ustar_thresholds=_filled(config.ustar_thresholds, 0.1))


def _values(thresholds) -> list:
    if not isinstance(thresholds, Mapping):
        return list(thresholds or ())
    return [x for v in thresholds.values()
            for x in (v.values() if isinstance(v, Mapping) else [v])]


def _filled(thresholds: Mapping, value: float) -> dict:
    return {k: _filled(v, value) if isinstance(v, Mapping) else value
            for k, v in thresholds.items()}


def _number(p) -> float | int:
    """``16`` for ``16.0``, as in a site file."""
    return int(p) if float(p).is_integer() else float(p)


def _without_reference(thresholds: Mapping) -> dict:
    from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
    ref = {float(p) for p in ONEFLUX_REF_PERCENTILES}
    return {k: _without_reference(v) if isinstance(v, Mapping) else v
            for k, v in thresholds.items() if isinstance(v, Mapping) or float(k) not in ref}


def _unknown(config: FluxConfig, co2: FluxConfig) -> dict:
    percentiles = list(co2.ustar_bootstrap_percentiles)
    if co2.ustar_reference and config.ustar_reference:
        from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
        percentiles += [p for p in ONEFLUX_REF_PERCENTILES if p not in percentiles]
    table = {_number(p): math.nan for p in percentiles}
    # The years are not known either. The key 0 is not a year of any data.
    return {0: table} if co2.ustar_threshold_type == 'vut' else table


def detected_thresholds(config: FluxConfig, scenarios: UstarScenarios) -> FluxConfig:
    """``config`` from :func:`with_co2_thresholds` with the thresholds that the
    CO2 flux detected.

    Args:
        config: Config of the CH4 or N2O flux.
        scenarios: ``levels.ustar_scenarios`` of the CO2 flux after Level 3.3.
    """
    return dataclasses.replace(config, ustar_thresholds=_detected(scenarios,
                                                                  config.ustar_reference))


def _detected(scenarios: UstarScenarios, reference: bool) -> dict:
    labels = [k for k in scenarios.percentiles
              if k in scenarios.main_labels or not scenarios.main_labels
              or (reference and k in scenarios.reference_labels)]
    if scenarios.threshold_type == 'cut':
        return {_number(scenarios.percentiles[k]): float(scenarios.thresholds[k]) for k in labels}
    years = [int(y) for y in scenarios.thresholds[labels[0]]]
    by_year = {k: {int(y): float(v) for y, v in scenarios.thresholds[k].items()} for k in labels}
    return {y: {_number(scenarios.percentiles[k]): by_year[k][y] for k in labels} for y in years}
