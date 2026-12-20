# TODO generalization bias

"""
GAP-FILLING: XGBOOST TIME SERIES IMPUTATION
============================================

Gradient boosting gap-filling with XGBoost.
Feature engineering pipeline and model scoring included.

Part of the diive library: https://github.com/holukas/diive
"""
import xgboost as xgb
from pandas import DataFrame, Series

from diive.core.ml.common import MlRegressorGapFillingBase


class XGBoostTS(MlRegressorGapFillingBase):
    """Gap-fill a time series with XGBoost gradient-boosting regression.

    See :meth:`__init__` for parameters, methods and attributes.
    """

    def __init__(self, input_df: DataFrame, target_col: str or tuple, verbose: int = 0,
                 test_size: float = 0.25, below_zero: str = None,
                 shap_max_rows: int = None, test_split: str = 'gaps',
                 night: Series = None, **kwargs):
        """Gap-filling for time series using XGBoost gradient boosting.

        Trains an XGBoost model on complete observations to predict missing values.
        Effective for non-linear relationships and complex temporal patterns.
        Requires pre-engineered features from FeatureEngineer.

        Args:
            input_df: DataFrame with target and pre-engineered feature columns.
                     Features should be created with FeatureEngineer.
                     Timestamps in DatetimeIndex.
            target_col: Column name of variable to gap-fill (string or tuple).
            verbose: Verbosity level: 0=silent, 1=progress, 2+=detailed.
                    Default: 0.
            test_size: Fraction of complete data for testing (0.0-1.0).
                      Default: 0.25. Only complete rows used for split.
            test_split: ``'gaps'`` (default) or ``'random'``: how the test records are
                       selected. ``'gaps'`` holds out artificial gaps with the lengths of
                       the real gaps of the target. See MlRegressorGapFillingBase.
            night: Optional flag, 1 at night and 0 by day, for the day and night rows of
                   ``scores_traintest_by_class_``.
            below_zero: How to treat predicted values below zero for variables that
                       cannot be negative (e.g. VPD, SW_IN, PPFD).
                       None (default): keep as-is. 'zero': clip to 0.
            shap_max_rows: Cap on rows used for SHAP feature importances.
                       None (default): explain every row. Set this on long records,
                       where SHAP dominates runtime. See MlRegressorGapFillingBase.
            **kwargs: XGBoost hyperparameters (n_estimators, max_depth,
                     learning_rate, min_child_weight, early_stopping_rounds,
                     random_state, n_jobs, subsample, colsample_bytree, etc).
                     See xgboost documentation.

        Methods:
            trainmodel(): Train on training data, evaluate on test data.
            fillgaps(): Train on all complete data, predict missing values.
            reduce_features(): Feature selection based on SHAP importance.
            report_traintest(): Print model evaluation metrics.
            report_gapfilling(): Print gap-filling results.
            get_gapfilled_target(): Return gap-filled series.
            get_flag(): Return gap-filling flags (0=observed, 1=gap-filled, 2=fallback).

        Attributes:
            model_: Trained XGBRegressor instance.
            gapfilling_df_: DataFrame with gap-filled target.
            feature_importances_: SHAP feature importance.
            scores_: In-sample scores of the gap-filling model (MAE, RMSE, R²).
            scores_traintest_: Scores on the held-out test split.

        Examples:
            See examples/gapfilling/gapfill_xgboost.py for complete example.
            See examples/gapfilling/gapfill_comparison.py for side-by-side comparison
            with MDS and Random Forest gap-filling.
        """

        # Pass to parent class
        super().__init__(
            regressor=xgb.XGBRegressor,
            input_df=input_df,
            target_col=target_col,
            verbose=verbose,
            test_size=test_size,
            below_zero=below_zero,
            shap_max_rows=shap_max_rows,
            test_split=test_split,
            night=night,
            **kwargs
        )


