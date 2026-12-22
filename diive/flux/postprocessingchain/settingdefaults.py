"""
POSTPROCESSINGCHAIN.SETTINGDEFAULTS: VALUES OF THE SETTINGS THAT ARE NOT SET
===========================================================================

Some ``FluxConfig`` settings are None by default. ``run_chain`` then uses a
value of its own, for example the window of the Hampel filter. This module
gives that value as text, so a viewer can show it next to an empty setting.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import inspect


def setting_defaults(settings: dict) -> dict[str, str]:
    """The value that ``run_chain`` uses for each setting that is not set, as text.

    Args:
        settings: ``{name: value}`` of ``FluxConfig`` settings, of one level or
            of all levels. A setting with the value None is not set. ``fluxcol``
            and ``ustar_bootstrap_detection_mode``, if given, select the
            default of ``storage_col`` and ``ustar_bootstrap_n_iter``.

    Returns:
        ``{name: text}`` for the settings that are None in ``settings`` and
        have a default. Settings without one (for example an optional
        column) are not in it.

    Example::

        setting_defaults({'outlier_sigma_daytime': None})
        # {'outlier_sigma_daytime': '5.5'}
    """
    unset = {k for k, v in settings.items() if v is None}
    out = {}
    hampel = _hampel_defaults()
    if 'outlier_window_length' in unset:
        records = hampel['window_length']
        out['outlier_window_length'] = (f"{records} records ({records / 48:g} days of "
                                        f"30-min data)")
    for name in ('outlier_sigma_daytime', 'outlier_sigma_nighttime'):
        if name in unset:
            out[name] = f"{hampel['n_sigma']:g}"
    if 'ustar_bootstrap_n_iter' in unset:
        from diive.flux.lowres.ustar_detection import _DEFAULT_N_ITER
        n = _DEFAULT_N_ITER.get(settings.get('ustar_bootstrap_detection_mode'))
        if n is not None:
            out['ustar_bootstrap_n_iter'] = f"{n} per year"
    if 'screen_storage_outliers' in unset and settings.get('fluxcol'):
        from diive.flux.lowres.storage_correction import screens_storage_by_default
        out['screen_storage_outliers'] = ('true' if screens_storage_by_default(settings['fluxcol'])
                                          else 'false')
    if 'storage_col' in unset and settings.get('fluxcol'):
        from diive.flux.postprocessingchain.levels.level31 import level31_storage_col
        col = level31_storage_col(settings['fluxcol'])
        if col is not None:
            out['storage_col'] = col
    if 'level2_test_settings' in unset:
        out['level2_test_settings'] = "the default tests of the chain"
    return out


def _hampel_defaults() -> dict:
    """Defaults of the Hampel test that ``run_chain`` runs at Level 3.2."""
    from diive.preprocessing.outlier_detection.stepwiseoutlierdetection import (
        StepwiseOutlierDetection)
    params = inspect.signature(StepwiseOutlierDetection.flag_outliers_hampel_test).parameters
    return {k: params[k].default for k in ('window_length', 'n_sigma')}
