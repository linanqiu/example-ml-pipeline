"""Main training script for the demand forecasting pipeline."""

import argparse
import logging
import os

import yaml

from pipeline.data_loader import load_data, prepare_train_test
from pipeline.features import (
    create_lag_features,
    create_rolling_features,
    encode_categoricals,
    impute_missing,
)
from pipeline.model import DemandModel
from pipeline.utils import *

logger = logging.getLogger(__name__)


def load_config(config_path):
    """Load YAML configuration file.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train demand forecasting model")
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to config file"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    # Setup
    log_file = config["output"]["log_file"]
    setup_logging(log_file)
    logger.info("Starting demand forecast training pipeline")
    logger.info("Config loaded from %s", args.config)

    seed = config["training"]["seed"]
    set_seed(seed)
    logger.info("Random seed set to %d", seed)

    # Load data
    df = load_data(config)

    # Feature engineering
    df = create_lag_features(df)
    df = create_rolling_features(df)

    numerical_cols = config["data"]["numerical_features"]
    df = impute_missing(df, numerical_cols)

    categorical_features = config["data"]["categorical_features"]
    target_col = config["data"]["target_column"]
    df = encode_categoricals(df, target_col, categorical_features)

    # Build feature list for model input
    feature_cols = list(config["data"]["numerical_features"]) + [
        col
        for col in df.columns
        if col
        not in config["data"]["numerical_features"]
        + [target_col, "sku_id", "week_date"]
    ]

    # Train/test split
    X_train, X_test, y_train, y_test = prepare_train_test(
        df, feature_cols, target_col, config
    )

    # Train model
    model = DemandModel(config)
    model.train(X_train, y_train)

    # Evaluate
    metrics = model.evaluate(X_test, y_test)

    # Feature importance
    importances = model.get_feature_importance(feature_cols)
    format_feature_importance(importances)

    # Save model
    output_path = config["output"]["model_path"]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model.save_model(output_path)

    logger.info("Training pipeline completed successfully")


if __name__ == "__main__":
    main()
