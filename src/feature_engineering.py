import os
from pathlib import Path

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


def _get_project_root() -> Path:
    project_root_env = os.getenv("PROJECT_ROOT")
    if project_root_env:
        return Path(project_root_env)
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _get_project_root()
INPUT_PATH   = PROJECT_ROOT / "artifacts" / "data_ingestion" / "cleaned_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "feature_engineering"


class FeatureEngineering:
    def __init__(
        self,
        input_path: Path = INPUT_PATH,
        artifacts_dir: Path = ARTIFACTS_DIR,
        iqr_multiplier: float = 3.0,
        min_category_size: int = 20,
        elasticity_clip: float = 10.0,
        min_price_change_pct: float = 1e-6,
        rolling_windows: list[int] | None = None,
    ):
        self.input_path = Path(input_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.iqr_multiplier = iqr_multiplier
        self.min_category_size = min_category_size
        self.elasticity_clip = elasticity_clip
        self.min_price_change_pct = min_price_change_pct
        self.rolling_windows = rolling_windows or [7, 30]

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load(self) -> pd.DataFrame:
        df = pd.read_csv(self.input_path)
        logger.info("Loaded input: %s", df.shape)
        return df

    # ------------------------------------------------------------------
    # Step 1 — Outlier removal
    # ------------------------------------------------------------------

    def _remove_price_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        mask_keep = pd.Series(True, index=df.index)

        for category, group in df.groupby("product_category_name"):
            if len(group) < self.min_category_size:
                continue
            q1 = group["price"].quantile(0.25)
            q3 = group["price"].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.iqr_multiplier * iqr
            upper = q3 + self.iqr_multiplier * iqr
            outliers = group[(group["price"] < lower) | (group["price"] > upper)]
            mask_keep.loc[outliers.index] = False

        removed = (~mask_keep).sum()
        logger.info("Price outliers removed: %d (%.2f%%)", removed, 100 * removed / len(df))
        return df[mask_keep].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 2 — Time features
    # ------------------------------------------------------------------

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        ts = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")

        df["month"]       = ts.dt.month
        df["quarter"]     = ts.dt.quarter
        df["day_of_week"] = ts.dt.dayofweek
        df["hour"]        = ts.dt.hour
        df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)

        first_listed = ts.groupby(df["product_id"]).transform("min")
        df["days_since_listed"] = (ts - first_listed).dt.days

        logger.info("Time features added.")
        return df

    # ------------------------------------------------------------------
    # Step 3 — Log-price
    # ------------------------------------------------------------------

    def _add_log_price(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["log_price"] = np.log1p(df["price"])
        logger.info("Log-price added.")
        return df

    # ------------------------------------------------------------------
    # Step 4 — Rolling demand
    # ------------------------------------------------------------------

    def _add_rolling_demand(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
        df = df.sort_values("order_purchase_timestamp")

        for w in self.rolling_windows:
            df[f"rolling_demand_{w}d"] = 0

        for _, group in df.groupby("product_id"):
            original_idx = group.index
            group = group.set_index("order_purchase_timestamp").sort_index()
            daily_qty = group["order_item_id"].resample("D").count()

            for w in self.rolling_windows:
                rolling = daily_qty.rolling(w, min_periods=1).sum().reindex(group.index, method="ffill").fillna(0)
                df.loc[original_idx, f"rolling_demand_{w}d"] = rolling.values

        logger.info("Rolling demand added.")
        return df

    # ------------------------------------------------------------------
    # Step 5 — Elasticity target (row-level, per month pair)
    # ------------------------------------------------------------------

    def _add_elasticity_target(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
        df["_year_month"] = df["order_purchase_timestamp"].dt.to_period("M")

        monthly = (
            df.groupby(["product_id", "_year_month"])
            .agg(avg_price=("price", "mean"), quantity=("order_id", "count"))
            .reset_index()
            .sort_values(["product_id", "_year_month"])
        )

        monthly["price_pct_change"]    = monthly.groupby("product_id")["avg_price"].pct_change()
        monthly["quantity_pct_change"] = monthly.groupby("product_id")["quantity"].pct_change()

        monthly["elasticity_target"] = np.where(
            monthly["price_pct_change"].abs() < self.min_price_change_pct,
            np.nan,
            monthly["quantity_pct_change"] / monthly["price_pct_change"],
        )
        monthly["elasticity_target"] = monthly["elasticity_target"].clip(
            -self.elasticity_clip, self.elasticity_clip
        )

        df = df.merge(
            monthly[["product_id", "_year_month", "elasticity_target"]],
            on=["product_id", "_year_month"],
            how="left",
        ).drop(columns="_year_month")

        logger.info("Elasticity target added. Non-null: %d", df["elasticity_target"].notna().sum())
        return df

    # ------------------------------------------------------------------
    # Step 6 — Historical elasticity (one row per product)
    # ------------------------------------------------------------------

    def _calculate_historical_elasticity(self, df: pd.DataFrame) -> pd.DataFrame:
        if "elasticity_target" not in df.columns:
            df = self._add_elasticity_target(df)

        elasticity_df = (
            df.groupby("product_id")["elasticity_target"]
            .median()
            .reset_index()
            .rename(columns={"elasticity_target": "historical_elasticity"})
        )

        # fallback 1: category median
        product_category = df[["product_id", "product_category_name"]].drop_duplicates("product_id")
        elasticity_df = elasticity_df.merge(product_category, on="product_id", how="left")

        cat_median = (
            df.groupby("product_category_name")["elasticity_target"]
            .median()
            .reset_index()
            .rename(columns={"elasticity_target": "cat_elasticity"})
        )
        elasticity_df = elasticity_df.merge(cat_median, on="product_category_name", how="left")

        # fallback 2: global median
        global_median = df["elasticity_target"].median()

        # mark products that need imputation BEFORE filling
        elasticity_df["elasticity_is_imputed"] = elasticity_df["historical_elasticity"].isna()

        elasticity_df["historical_elasticity"] = (
            elasticity_df["historical_elasticity"]
            .fillna(elasticity_df["cat_elasticity"])
            .fillna(global_median)
        )
        elasticity_df = elasticity_df.drop(columns=["cat_elasticity", "product_category_name"])

        imputed_count = elasticity_df["elasticity_is_imputed"].sum()
        logger.info("Imputed elasticity (category/global fallback): %d products", imputed_count)

        def classify(e):
            if pd.isna(e):   return "unknown"
            if e < -1:       return "elastic"
            if -1 <= e <= 0: return "inelastic"
            return "positive"

        elasticity_df["elasticity_class"] = elasticity_df["historical_elasticity"].apply(classify)

        logger.info("Elasticity class distribution:\n%s", elasticity_df["elasticity_class"].value_counts().to_string())
        return elasticity_df

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _save(self, df: pd.DataFrame, elasticity_df: pd.DataFrame) -> tuple:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        features_path   = self.artifacts_dir / "engineered_features.csv"
        elasticity_path = self.artifacts_dir / "historical_elasticity.csv"

        df.to_csv(features_path, index=False)
        elasticity_df.to_csv(elasticity_path, index=False)

        logger.info("Saved engineered_features.csv: %s", df.shape)
        logger.info("Saved historical_elasticity.csv: %s", elasticity_df.shape)
        return features_path, elasticity_path

    # ------------------------------------------------------------------
    # Entrypoint
    # ------------------------------------------------------------------

    def run(self) -> tuple:
        df = self._load()
        df = self._remove_price_outliers(df)
        df = self._add_time_features(df)
        df = self._add_log_price(df)
        df = self._add_rolling_demand(df)
        df = self._add_elasticity_target(df)
        elasticity_df = self._calculate_historical_elasticity(df)
        df = df.merge(elasticity_df, on="product_id", how="left")
        self._save(df, elasticity_df)
        return df, elasticity_df


if __name__ == "__main__":
    import yaml
    with open(PROJECT_ROOT / "params.yaml") as f:
        params = yaml.safe_load(f)
    p = params["feature_engineering"]
    fe = FeatureEngineering(
        iqr_multiplier=p["iqr_multiplier"],
        elasticity_clip=p["elasticity_clip"],
        min_price_change_pct=p["min_price_change_pct"],
        rolling_windows=p["rolling_windows"],
    )
    df, elasticity_df = fe.run()
    print(df.head())
    print(elasticity_df.head())
