"""
FLUX - LOW-RESOLUTION PROCESSING
=================================

30-min flux analysis: quality control, storage correction, USTAR filtering, uncertainty,
time lags, footprints and the open-path self-heating correction.

Part of the diive library: https://github.com/holukas/diive
"""

from diive.flux.lowres.boundarylayer import boundary_layer_height
from diive.flux.lowres.common import detect_fluxbasevar
from diive.flux.lowres.footprint import (FFPClimatology, FFPDataClimatology, FFPFootprint,
                                         ffp_climatology, ffp_climatology_from_data,
                                         ffp_footprint)
from diive.flux.lowres.hqflux import analyze_highest_quality_flux
from diive.flux.lowres.selfheating import ScopApplicator
from diive.flux.lowres.timelag_analysis import TimeLagAnalysis
from diive.flux.lowres.uncertainty import RandomUncertaintyPAS20
from diive.flux.lowres.ustarthreshold import FlagMultipleConstantUstarThresholds
from diive.flux.lowres.ustarthreshold import FlagMultipleVariableUstarThresholds
from diive.flux.lowres.ustar_mp_detection import UstarMovingPointDetection
from diive.flux.lowres.ustar_vekuri_detection import UstarVekuriThresholdDetection
from diive.flux.lowres.ustar_bootstrap import UstarBootstrapThresholds
from diive.flux.lowres.ustar_cp_detection import UstarChangePointDetection
from diive.flux.lowres.ustar_detection import UstarThresholdDetection
from diive.flux.lowres.ustar_reddyproc_detection import UstarReddyProcDetection

__all__ = [
    'detect_fluxbasevar',
    'analyze_highest_quality_flux',
    'boundary_layer_height',
    'ffp_footprint',
    'ffp_climatology',
    'ffp_climatology_from_data',
    'FFPFootprint',
    'FFPClimatology',
    'FFPDataClimatology',
    'ScopApplicator',
    'TimeLagAnalysis',
    'RandomUncertaintyPAS20',
    'FlagMultipleConstantUstarThresholds',
    'FlagMultipleVariableUstarThresholds',
    'UstarMovingPointDetection',
    'UstarVekuriThresholdDetection',
    'UstarBootstrapThresholds',
    'UstarThresholdDetection',
    'UstarChangePointDetection',
    'UstarReddyProcDetection',
]
