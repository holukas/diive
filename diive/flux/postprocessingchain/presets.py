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

A field that differs from its ``FluxConfig`` default is a user setting, and
the preset does not change it. Given u* thresholds (``ustar_thresholds``)
also count as a user setting: the preset then does not switch on the u*
detection (``ustar_detection_mode`` stays ``'constant'``). The preset still
sets the other u* fields. Thus, the given thresholds must fit the preset:

* ``'diive'`` applies one threshold per percentile (CUT), so a list of
  thresholds with ``ustar_labels`` is correct.
* ``'reddyproc-1.3.4'`` applies one threshold per year (VUT), so it needs
  thresholds per year, ``{year: {percentile: threshold}}``.
* ``'oneflux-1.3.7'`` applies VUT and selects the REF, so it needs thresholds
  per year that include the 40 ONEFlux REF percentiles.

For a list of thresholds with a VUT preset, ``run_chain`` raises an error. The
exception is a water or heat flux such as LE with ``ustar_thresholds=[0]``: the
u* filter is not for this flux, and the preset sets no u* field.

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
    except (KeyError, TypeError):  # TypeError: a list, for example
        from diive.core.utils.names import did_you_mean
        raise ValueError(f"Unknown preset {name!r}. "
                         f"{did_you_mean(str(name), PRESETS)}") from None


def with_ustar_lines(fluxcol: str, table: Mapping) -> dict:
    """A ``[flux.*]`` table with the settings for no u* filter, if the flux is
    a water or heat flux and the table has no ``ustar_*`` key.

    The u* filter is only for CO2, CH4 and N2O fluxes. For another flux, such as
    ``LE``, the table gets ``ustar_thresholds = [0]`` and ``ustar_labels =
    ["CUT_NONE"]``. All other tables stay as they are.
    """
    from diive.flux.lowres.common import fluxbasevars_fluxnetfile, is_energy_flux
    table = dict(table)
    if (is_energy_flux(fluxbasevars_fluxnetfile.get(fluxcol, ''))
            and not any(str(key).startswith('ustar_') for key in table)):
        table.update(ustar_thresholds=[0], ustar_labels=['CUT_NONE'])
    return table


def no_ustar_filter(config: FluxConfig) -> bool:
    """True for a water or heat flux whose given u* thresholds (a list) are
    all 0. Level 3.3 then keeps all records."""
    from diive.flux.lowres.common import fluxbasevars_fluxnetfile, is_energy_flux
    thresholds = config.ustar_thresholds
    return (is_energy_flux(fluxbasevars_fluxnetfile.get(config.fluxcol, ''))
            and config.ustar_detection_mode == 'constant'
            and isinstance(thresholds, (list, tuple)) and len(thresholds) > 0
            and all(v == 0 for v in thresholds))


def preset_fields(preset: str, fluxcol: str) -> dict:
    """``FluxConfig`` values that the preset has for the flux ``fluxcol``.

    For a CO2 flux these are all ``fields`` of the preset. For another flux,
    for example LE, the ``partition_*`` fields are left out: partitioning into
    GPP and RECO is only for CO2.

    Args:
        preset: Preset name, see :data:`PRESETS`.
        fluxcol: Name of the flux column, for example ``'FC'``.
    """
    from diive.flux.lowres.common import is_co2_flux
    fields = dict(get_preset(preset).fields)
    if is_co2_flux(fluxcol):
        return fields
    return {name: value for name, value in fields.items() if not name.startswith('partition_')}


def preset_overrides(config: FluxConfig, preset: str, keep=()) -> dict:
    """``FluxConfig`` values that the preset sets on ``config``.

    A field of ``config`` counts as set by the user when its value differs
    from the ``FluxConfig`` default, or when it is in ``keep``. Such a field
    keeps its value, and the preset does not set it. A field that has its
    default value gets the preset value.

    The partitioning fields are left out for a flux that is not a CO2 flux
    (see :func:`preset_fields`).

    One exception: when ``config.ustar_thresholds`` is given (not ``None``
    and not empty), the preset does not set ``ustar_detection_mode``. The
    mode stays ``'constant'``, so the chain uses the given thresholds and
    does not detect them. The preset still sets all other fields, also the
    other u* fields.

    For a water or heat flux with the threshold 0 (no u* filter, see
    :func:`no_ustar_filter`), the preset sets no u* field.

    Args:
        config: Configuration to apply the preset to.
        preset: Preset name, see :data:`PRESETS`.
        keep: Names of fields that the user gave, also with their default
            value. A site file passes the keys of its ``[flux.*]`` table.

    Returns:
        ``{field: value}`` for the fields the preset changes.
    """
    from diive.flux.postprocessingchain.codegen import _config_defaults
    defaults = _config_defaults()
    # Given thresholds are a decision of the user: do not replace them with
    # detected thresholds.
    user_fields = set(keep) | ({'ustar_detection_mode'} if config.ustar_thresholds else set())
    if no_ustar_filter(config):
        # VUT and the REF need thresholds per year, which make no sense without a filter
        user_fields |= {name for name in defaults if name.startswith('ustar_')}
    return {name: value for name, value in preset_fields(preset, config.fluxcol).items()
            if name not in user_fields and getattr(config, name) == defaults[name]}


def apply_preset(config: FluxConfig, preset: str, keep=()) -> FluxConfig:
    """Return a copy of ``config`` with the modes of ``preset``.

    Fields that differ from their ``FluxConfig`` default, and the fields in
    ``keep``, are user settings and keep their values. Given u* thresholds
    (``ustar_thresholds``) keep ``ustar_detection_mode='constant'`` (see
    :func:`preset_overrides`).

    To keep a field at its default value against the preset, name it in
    ``keep``. For example, one given threshold per percentile (CUT) with the
    other ONEFlux modes::

        cfg = apply_preset(cfg, 'oneflux-1.3.7',
                           keep=['ustar_threshold_type', 'ustar_reference',
                                 'partition_reference'])
        data = run_chain(data, cfg)

    A site file does this for every key of its ``[flux.*]`` table.

    Args:
        config: Configuration to apply the preset to. It is not changed.
        preset: Preset name, see :data:`PRESETS`.
        keep: Names of fields that keep their value, also their default value.

    Returns:
        A new ``FluxConfig``.
    """
    return dataclasses.replace(config, **preset_overrides(config, preset, keep=keep))
