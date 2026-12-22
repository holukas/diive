"""
OUTLIER DETECTION: MULTI-METHOD FLAGGING
=========================================

Statistical and density-based methods for identifying anomalies: Hampel, z-score, local SD,
Local Outlier Factor, trim, absolute limits, manual removal, and incremental change detection.
Chain multiple methods sequentially via StepwiseOutlierDetection.

Part of the diive library: https://github.com/holukas/diive
"""

from diive.preprocessing.outlier_detection.absolutelimits import (
    AbsoluteLimits,
    AbsoluteLimitsDaytimeNighttime,
)
from diive.preprocessing.outlier_detection.hampel import Hampel
from diive.preprocessing.outlier_detection.hampeldecision import HampelDecision
from diive.preprocessing.outlier_detection.incremental import zScoreIncrements
from diive.preprocessing.outlier_detection.localsd import LocalSD
from diive.preprocessing.outlier_detection.lof import (
    LocalOutlierFactor,
    LocalOutlierFactorAllData,
    LocalOutlierFactorDaytimeNighttime,
)
from diive.preprocessing.outlier_detection.manualremoval import ManualRemoval
from diive.preprocessing.outlier_detection.negativenight import NegativeNighttime
from diive.preprocessing.outlier_detection.negativenights import NegativeNights
from diive.preprocessing.outlier_detection.stepwiseoutlierdetection import StepwiseOutlierDetection
from diive.preprocessing.outlier_detection.trim import TrimLow
from diive.preprocessing.outlier_detection.zscore import (
    zScore,
    zScoreRolling,
)

# Aliases for compatibility. The *DaytimeNighttime names that needed a changed
# default are defined next to their base class, not aliased here.
# Hampel already defaults to separate_day_night=True, so its alias is accurate.
HampelDaytimeNighttime = Hampel
hampel = Hampel
hampel_daytime_nighttime = Hampel
absolute_limits_daytime_nighttime = AbsoluteLimitsDaytimeNighttime
zscore_increments = zScoreIncrements
zscore = zScore
zscore_rolling = zScoreRolling

__all__ = [
    'AbsoluteLimits',
    'AbsoluteLimitsDaytimeNighttime',
    'absolute_limits_daytime_nighttime',
    'Hampel',
    'HampelDaytimeNighttime',
    'HampelDecision',
    'hampel',
    'hampel_daytime_nighttime',
    'zScoreIncrements',
    'zscore_increments',
    'LocalSD',
    'LocalOutlierFactor',
    'LocalOutlierFactorAllData',
    'LocalOutlierFactorDaytimeNighttime',
    'ManualRemoval',
    'StepwiseOutlierDetection',
    'TrimLow',
    'NegativeNighttime',
    'NegativeNights',
    'zScore',
    'zscore',
    'zScoreRolling',
    'zscore_rolling',
]
