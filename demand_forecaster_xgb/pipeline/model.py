"""XGBoost model wrapper for demand forecasting."""

import logging
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


class DemandModel:
    """XGBoost regression model for demand prediction."""

    def __init__(self, config):
        """Initialize model with hyperparameters from config.

        Args:
            config: Configuration dictionary with model parameters.
        """
        model_cfg = config["model"]
        self.model = xgb.XGBRegressor(
            objective=model_cfg["objective"],
            n_estimators=model_cfg["n_estimators"],
            max_depth=model_cfg["max_depth"],
            learning_rate=model_cfg["learning_rate"],
            min_child_weight=model_cfg["min_child_weight"],
            subsample=model_cfg["subsample"],
            colsample_bytree=model_cfg["colsample_bytree"],
            eval_metric=model_cfg["eval_metric"],
            random_state=model_cfg["seed"],
            verbosity=0,
        )
        logger.info(
            "Initializing XGBRegressor: objective=%s, n_estimators=%d, max_depth=%d",
            model_cfg["objective"],
            model_cfg["n_estimators"],
            model_cfg["max_depth"],
        )

    def train(self, X_train, y_train):
        """Train the model on training data.

        Args:
            X_train: Training features array.
            y_train: Training target array.
        """
        logger.info(
            "Training %d boosting rounds...", self.model.n_estimators
        )
        start = time.time()
        self.model.fit(X_train, y_train)
        elapsed = time.time() - start
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        logger.info("Training completed in %dm %ds", minutes, seconds)

    def evaluate(self, X_test, y_test):
        """Evaluate model on test data.

        Computes RMSE, MAE, R-squared, and MAPE. MAPE is computed
        only on samples where actual demand is non-zero.

        Args:
            X_test: Test features array.
            y_test: Test target array.

        Returns:
            Dictionary of evaluation metrics.
        """
        y_pred = self.model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # MAPE: exclude zero-demand samples where division is undefined
        non_zero_mask = y_test != 0
        zero_count = int(np.sum(~non_zero_mask))
        mape = (
            np.mean(
                np.abs(
                    (y_test[non_zero_mask] - y_pred[non_zero_mask])
                    / y_test[non_zero_mask]
                )
            )
            * 100
        )

        logger.info("=== Model Evaluation ===")
        logger.info("RMSE: %.4f", rmse)
        logger.info("MAE: %.4f", mae)
        logger.info("R-squared: %.4f", r2)
        if zero_count > 0:
            logger.warning(
                "Warning: %s samples with zero actual demand excluded from MAPE calculation",
                f"{zero_count:,}",
            )
        logger.info(
            "MAPE: %.2f%% (excluding %s zero-demand samples)",
            mape,
            f"{zero_count:,}",
        )

        return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}

    def get_feature_importance(self, feature_names):
        """Get feature importance scores sorted by importance.

        Args:
            feature_names: List of feature names matching training columns.

        Returns:
            DataFrame with feature and importance columns, sorted descending.
        """
        importances = self.model.feature_importances_
        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values("importance", ascending=False)
        importance_df = importance_df.reset_index(drop=True)
        return importance_df

    def save_model(self, path):
        """Save trained model to file.

        Args:
            path: Output file path (JSON format).
        """
        self.model.save_model(path)
        logger.info("Model saved to %s", path)
