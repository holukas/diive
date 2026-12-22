"""
LEVELS: COMPOSABLE FLUX PROCESSING LEVEL CALLABLES
====================================================

Standalone pure functions, one per level.  Each ``run_level*`` function
accepts a ``FluxLevelData`` container and returns a new one — no shared
mutable state.

Exception — factories: ``make_level32_detector(data)`` returns a tuple
``(data, sod)`` because it may pre-emptively cascade-reset the container
in the L3.2 re-run case; the caller must rebind ``data`` to the returned
value. ``make_level41_engineer(data, features, **kw)`` returns a
``FeatureEngineer`` and does not modify ``data``.

Part of the diive library: https://github.com/holukas/diive
"""

from diive.flux.postprocessingchain.levels._init import init_flux_data
from diive.flux.postprocessingchain.levels.level2 import (
    VM97_SUBTESTS,
    level2_test_inputs,
    run_level2,
)
from diive.flux.postprocessingchain.levels.level31 import (
    level31_storage_col,
    run_level31,
)
from diive.flux.postprocessingchain.levels.level32 import (
    FLUXIT_FLUX_LIMITS, flag_flux_limits, level32_decision, make_level32_detector,
    nighttime_uncertainty, run_level32,
)
from diive.flux.postprocessingchain.levels.level33 import (
    run_level33_constant_ustar,
    run_level33_ustar_detection,
    run_level33_variable_ustar,
    ustar_scenario_labels,
)
from diive.flux.postprocessingchain.levels.level41 import (
    make_level41_engineer,
    run_level41_mds,
    run_level41_rf,
    run_level41_ustar_reference,
    run_level41_xgb,
    run_level41_xgb_wetnight,
)
from diive.flux.postprocessingchain.levels.level42 import (
    run_level42_daytime_diive,
    run_level42_daytime_oneflux,
    run_level42_daytime_reddyproc,
    run_level42_nighttime_diive,
    run_level42_nighttime_oneflux,
    run_level42_nighttime_reddyproc,
    run_level42_partitioning,
    run_level42_ustar_reference,
)

__all__ = [
    'init_flux_data',
    'run_level2',
    'VM97_SUBTESTS',
    'level2_test_inputs',
    'run_level31',
    'level31_storage_col',
    'FLUXIT_FLUX_LIMITS',
    'flag_flux_limits',
    'level32_decision',
    'make_level32_detector',
    'nighttime_uncertainty',
    'run_level32',
    'run_level33_constant_ustar',
    'run_level33_ustar_detection',
    'run_level33_variable_ustar',
    'ustar_scenario_labels',
    'make_level41_engineer',
    'run_level41_mds',
    'run_level41_rf',
    'run_level41_xgb',
    'run_level41_xgb_wetnight',
    'run_level41_ustar_reference',
    'run_level42_nighttime_oneflux',
    'run_level42_nighttime_reddyproc',
    'run_level42_daytime_reddyproc',
    'run_level42_daytime_oneflux',
    'run_level42_nighttime_diive',
    'run_level42_daytime_diive',
    'run_level42_partitioning',
    'run_level42_ustar_reference',
]
