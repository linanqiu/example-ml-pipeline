"""Feature engineering for demand forecasting pipeline."""

import logging

import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


def create_lag_features(df):
    """Create lagged demand features.

    Generates 1-week, 4-week, 13-week, and 52-week lag features
    grouped by SKU.

    Args:
        df: DataFrame with sku_id and units_sold columns.

    Returns:
        DataFrame with lag feature columns added.
    """
    df = df.copy()
    logger.info("Creating lag features: lag_1w, lag_4w, lag_13w, lag_52w")

    df = df.sort_values(["sku_id", "week_date"])

    df["lag_1w_demand"] = df.groupby("sku_id")["units_sold"].shift(1)
    df["lag_4w_demand"] = df.groupby("sku_id")["units_sold"].shift(4)
    df["lag_13w_demand"] = df.groupby("sku_id")["units_sold"].shift(13)
    df["lag_52w_demand"] = df.groupby("sku_id")["units_sold"].shift(52)

    return df


def create_rolling_features(df):
    """Create rolling window statistics.

    Computes trailing 4-week average demand and rolling standard deviation
    grouped by SKU.

    Args:
        df: DataFrame with sku_id and units_sold columns, sorted by date.

    Returns:
        DataFrame with rolling feature columns added.
    """
    df = df.copy()
    logger.info("Creating rolling features: avg_demand_4w, rolling_std_4w")

    # Compute trailing 4-week average demand
    df["avg_demand_4w"] = df.groupby("sku_id")["units_sold"].transform(
        lambda x: x.rolling(4).mean()
    )

    # Compute 4-week rolling standard deviation
    df["rolling_std_4w"] = df.groupby("sku_id")["units_sold"].transform(
        lambda x: x.rolling(4).std().shift(1)
    )

    return df


def impute_missing(df, numerical_cols):
    """Impute missing values with column medians.

    Args:
        df: DataFrame with potential missing values.
        numerical_cols: List of numerical column names to impute.

    Returns:
        DataFrame with missing values filled.
    """
    df = df.copy()
    total_missing = df[numerical_cols].isna().sum().sum()

    column_medians = df[numerical_cols].median()
    df[numerical_cols] = df[numerical_cols].fillna(column_medians)

    logger.info("Imputed %s missing values with column medians", f"{total_missing:,}")
    return df


def encode_categoricals(df, target_col, categorical_features):
    """Encode categorical features.

    Applies label encoding to region and store_type, and target
    encoding (mean of target) to product_category.

    Args:
        df: DataFrame with categorical columns.
        target_col: Name of the target column for target encoding.
        categorical_features: List of categorical column names from config.

    Returns:
        DataFrame with encoded categorical columns.
    """
    df = df.copy()

    # Label encode region and store_type
    label_encoded = []
    for col in categorical_features:
        if col in ("region", "store_type"):
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoded.append(f"{col} ({len(le.classes_)} categories)")

    logger.info("Encoded %s with LabelEncoder", ", ".join(label_encoded))

    # Target encode product_category using mean target value
    if "product_category" in categorical_features:
        n_categories = df["product_category"].nunique()
        df["product_category_enc"] = df.groupby("product_category")[
            target_col
        ].transform("mean")
        df = df.drop(columns=["product_category"])
        logger.info(
            "Target-encoded product_category (%d categories) using mean %s",
            n_categories,
            target_col,
        )

    return df
