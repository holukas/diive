"""
POSTPROCESSINGCHAIN.PRESETS: NAMED CHAIN PRESETS FOR REFERENCE PROCESSINGS
==========================================================================

A preset sets all method modes of the chain at once, so that one name selects
a reference processing: ``'oneflux-1.3.7'``, ``'reddyproc-1.3.4'`` or
``'diive'``. A preset only selects modes that exist. It does not change a
method, and it does not set column names, the extra gap-filling methods
(``gapfill_mds``, ``gapfill_rf``, ``gapfill_xgb``, ``gapfill_xgb_wetnight``)
or any other field. It sets the main gap-filling method (``gapfill_main``):
MDS for ``'oneflux-1.3.7'`` and ``'reddyproc-1.3.4'``, XGBoost for
``'diive'``.

Use it with ``run_chain(data, config, preset='oneflux-1.3.7')``, or expand it
first with :func:`apply_preset` to see or change the resulting ``FluxConfig``.

Each preset names the parity harnesses (folders in
``diive-data/references/``, outside the repository) that check its methods
against the reference code. Run them again after a change to a port.

The REF of the ``'oneflux-1.3.7'`` preset equals the ONEFlux REF only on
input that ONEFlux filtered: diive keeps the first record after a period with
low u*, ONEFlux removes it (L74).

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from diive.flux.postprocessingchain.container import FluxConfig


@dataclass(frozen=True)
class ChainPreset:
    """One named preset: the ``FluxConfig`` values it sets and its parity harnesses.

    ``name`` is the preset name (e.g. ``'oneflux-1.3.7'``), ``description``
    says what the preset reproduces and its limits, ``fields`` holds the
    ``FluxConfig`` values the preset sets, and ``harnesses`` names the parity
    harnesses in ``diive-data/references/`` that check the selected methods.
    """
    name: str
    description: str
    fields: Mapping
    harnesses: tuple[str, ...]


def _preset(name: str, description: str, fields: dict, harnesses: tuple) -> ChainPreset:
    return ChainPreset(name=name, description=description,
                       fields=MappingProxyType(fields), harnesses=harnesses)


PRESETS: Mapping[str, ChainPreset] = MappingProxyType({p.name: p for p in (
    _preset(
        'oneflux-1.3.7',
        "ONEFlux 1.3.7 (ICOS, FLUXNET2015): u* thresholds detected with moving "
        "point and change point, per year (VUT), REF selection of NEE, GPP and "
        "RECO, MDS bit for bit as gf_mds with the long gaps removed as in the "
        "FLUXNET product, nighttime partitioning bit for bit as ONEFlux. "
        "The REF equals the ONEFlux REF only on input that ONEFlux filtered: "
        "diive keeps the first record after a period with low u*, ONEFlux "
        "removes it (L74).",
        {
            'ustar_detection_mode': 'bootstrap',
            'ustar_bootstrap_detection_mode': 'oneflux',
            'ustar_bootstrap_percentiles': (16, 50, 84),
            'ustar_threshold_type': 'vut',
            'ustar_nighttime_only': False,
            'ustar_reference': True,
            'gapfill_main': 'mds',
            'mds_mode': 'oneflux',
            'mds_fill_long_gaps': False,
            'partition_method': 'nighttime',
            'partition_mode': 'oneflux',
            'partition_gapfill_method': 'mds',
            'partition_reference': True,
        },
        ('ustar_parity/mp/', 'ustar_parity/cp/', 'ustar_parity/ref/',
         'ustar_parity/ure/', 'mds_parity_oneflux/', 'oneflux_parity/'),
    ),
    _preset(
        'reddyproc-1.3.4',
        "REddyProc 1.3.4: u* thresholds per year (VUT) at the 5th, 50th and "
        "95th percentile, u* filtering of nighttime records only, MDS with "
        "the REddyProc rules, nighttime partitioning as REddyProc. REddyProc "
        "has no REF selection.",
        {
            'ustar_detection_mode': 'bootstrap',
            'ustar_bootstrap_detection_mode': 'reddyproc',
            'ustar_bootstrap_percentiles': (5, 50, 95),
            'ustar_threshold_type': 'vut',
            'ustar_nighttime_only': True,
            'ustar_reference': False,
            'gapfill_main': 'mds',
            'mds_mode': 'reddyproc',
            'mds_fill_long_gaps': True,
            'partition_method': 'nighttime',
            'partition_mode': 'reddyproc',
            'partition_gapfill_method': 'mds',
            'partition_reference': False,
        },
        ('ustar_parity/reddyproc/', 'mds_parity_reddyproc/', 'reddyproc_parity/'),
    ),
    _preset(
        'diive',
        "diive defaults: u* thresholds detected as ONEFlux, one constant "
        "threshold per percentile (CUT), XGBoost as the main gap-filling "
        "method (MDS, if run as an extra method, with the symmetric mean of "
        "Vekuri et al. (2023) in daytime), nighttime partitioning with the "
        "diive fixes of ONEFlux from the XGBoost gap-filled NEE. No REF "
        "selection. The diive modes differ from the references on purpose, "
        "so only the ONEFlux parts have parity harnesses.",
        {
            'ustar_detection_mode': 'bootstrap',
            'ustar_bootstrap_detection_mode': 'oneflux',
            'ustar_bootstrap_percentiles': (16, 50, 84),
            'ustar_threshold_type': 'cut',
            'ustar_nighttime_only': False,
            'ustar_reference': False,
            'gapfill_main': 'xgb',
            'mds_mode': 'diive',
            'mds_fill_long_gaps': True,
            'partition_method': 'nighttime',
            'partition_mode': 'diive',
            'partition_gapfill_method': None,
            'partition_reference': False,
        },
        ('ustar_parity/mp/', 'ustar_parity/cp/', 'mds_vekuri_validation/',
         'oneflux_parity/'),
    ),
)})


def get_preset(name: str) -> ChainPreset:
    """Return the preset ``name``. Raises ``ValueError`` for an unknown name."""
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"Unknown preset {name!r}. Available presets: "
                         f"{list(PRESETS)}.") from None


def preset_overrides(config: FluxConfig, preset: str) -> dict:
    """``FluxConfig`` values that the preset sets on ``config``.

    A field of ``config`` counts as set by the user when its value differs
    from the ``FluxConfig`` default. Such a field keeps its value, and the
    preset does not set it. A field that has its default value gets the
    preset value.

    Args:
        config: Configuration to apply the preset to.
        preset: Preset name, see :data:`PRESETS`.

    Returns:
        ``{field: value}`` for the fields the preset changes.
    """
    from diive.flux.postprocessingchain.codegen import _config_defaults
    defaults = _config_defaults()
    return {name: value for name, value in get_preset(preset).fields.items()
            if getattr(config, name) == defaults[name]}


def apply_preset(config: FluxConfig, preset: str) -> FluxConfig:
    """Return a copy of ``config`` with the modes of ``preset``.

    Fields that differ from their ``FluxConfig`` default are user settings and
    keep their values (see :func:`preset_overrides`). Thus, a preset cannot
    set a field back to its default value. To do that, expand the preset with
    this function and change the field with ``dataclasses.replace``, then call
    ``run_chain`` without ``preset``::

        cfg = apply_preset(cfg, 'oneflux-1.3.7')
        cfg = dataclasses.replace(cfg, ustar_detection_mode='constant',
                                  ustar_thresholds=thresholds)
        data = run_chain(data, cfg)

    Args:
        config: Configuration to apply the preset to. It is not changed.
        preset: Preset name, see :data:`PRESETS`.

    Returns:
        A new ``FluxConfig``.
    """
    return dataclasses.replace(config, **preset_overrides(config, preset))
