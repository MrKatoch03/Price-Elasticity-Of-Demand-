import logging
import os
import warnings
from pathlib import Path

import pandas as pd
from prophet import Prophet
from utils.logger import get_logger

logger = get_logger(__name__)

# Prophet/Stan prints a lot; silence it
warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

def _get_project_root() -> Path:
    project_root_env = os.getenv("PROJECT_ROOT")
    if project_root_env:
        return Path(project_root_env)
    return Path(__file__).resolve().parent.parent

PROJECT_ROOT  = _get_project_root()
INPUT_PATH    = PROJECT_ROOT / "artifacts" / "feature_engineering" / "engineered_features.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "prophet_forecasting"

class ProphetForecasting:
    def __init__(
            self,
            input_path: Path = INPUT_PATH,
            artifacts_dir: Path = ARTIFACTS_DIR,
            forecast_horizon: int = 30,
            min_product_days: int = 10,
            min_category_days: int = 30,
    ):
        self.input_path = Path(input_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.forecast_horizon = forecast_horizon
        self.min_product_days = min_product_days
        self.min_category_days = min_category_days

    def _load(self) -> pd.DataFrame:
        df = pd.read_csv(self.input_path, parse_dates=["order_purchase_timestamp"])
        logger.info("Loaded: %s", df.shape)
        return df

    def _daily_demand(self, df: pd.DataFrame, group_col: str) -> pd.DataFrame:
        df = df.copy()
        df['_date'] = df["order_purchase_timestamp"].dt.normalize()
        return (
            df.groupby([group_col, "_date"])
            .size()
            .reset_index(name="demand")
        )

    def _fit_prophet(self, dates: pd.Series, counts: pd.Series) -> dict:
        ts = (
            pd.DataFrame({"ds": pd.to_datetime(dates.values), "y": counts.values})
            .sort_values("ds")
        )

        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
        )

        m.fit(ts)
        future = m.make_future_dataframe(periods=self.forecast_horizon, freq="D")
        forecast = m.predict(future)
        horizon = forecast.tail(self.forecast_horizon)

        return {
            "prophet_forecast_demands": max(0.0, float(horizon['yhat'].mean())),
            "prophet_trend": float(
                (horizon["trend"].iloc[-1] - horizon['trend'].iloc[0])
                / max(1, self.forecast_horizon)
            ),
        }

    def _build_category_models(self, df: pd.DataFrame) -> dict:
        daily_cat = self._daily_demand(df, "product_category_name")
        cat_models: dict = {}
        cats = daily_cat["product_category_name"].unique()
        total = len(cats)

        for i, (cat, group) in enumerate(daily_cat.groupby("product_category_name"), 1):
            if group["_date"].nunique() < self.min_category_days:
                continue
            try:
                cat_models[cat] = self._fit_prophet(group["_date"], group["demand"])
                logger.info("Category [%d/%d] fitted: %s", i, total, cat)
            except Exception as e:
                logger.error("Category Prophet Failed for %s: %s", cat, str(e))
        logger.info("Category models fitted: %d / %d", len(cat_models), total)
        return cat_models

    def _build_global_model(self, df: pd.DataFrame) -> dict:
        df = df.copy()
        df["_date"] = df["order_purchase_timestamp"].dt.normalize()
        daily = df.groupby("_date").size().reset_index(name="demand")
        try:
            result = self._fit_prophet(daily["_date"], daily["demand"])
            logger.info("Global Prophet fitted")
            return result
        except Exception as e:
            logger.error("Global Prophet failed: %s", str(e))
            return {
                "prophet_forecast_demand": 0.0,
                "prophet_trend": 0.0,
            }

    def _get_product_forecast(self, df: pd.DataFrame) -> pd.DataFrame:
        product_category = (
            df[["product_id", "product_category_name"]]
            .drop_duplicates("product_id")
            .set_index("product_id")
        )

        logger.info("Fitting category-level Prophet models..")
        cat_models = self._build_category_models(df)

        logger.info("Fitting global Prophet model..")
        global_model = self._build_global_model(df)

        daily_product = self._daily_demand(df, "product_id")
        total = daily_product['product_id'].nunique()
        logger.info("Fitting per-product Prophet (%d products)...", total)

        records = []
        for i, (product_id, group) in enumerate(daily_product.groupby("product_id"), 1):
            if i % 500 == 0:
                logger.info("Prophet: %d / %d products", i, total)

            result = None
            if group["_date"].nunique() >= self.min_product_days:
                try:
                    result = {
                        **self._fit_prophet(group["_date"], group["demand"]),
                        "prophet_source": "product",
                    }
                except Exception as e:
                    logger.debug("Product %s Prophet failed: %s", product_id, e)

            if result is None:
                cat = product_category.loc[product_id, "product_category_name"]
                if cat in cat_models:
                    result = {
                        **cat_models[cat],
                        "prophet_source": "category",
                    }
                else:
                    result = {
                        **global_model,
                        "prophet_source": "global",
                    }
            records.append({"product_id": product_id, **result})

        forecast_df = pd.DataFrame(records)
        logger.info(
            "Prophet source distribution: \n%s",
            forecast_df["prophet_source"].value_counts().to_string(),
        )
        return forecast_df

    def _save(self, df: pd.DataFrame, forecast_df: pd.DataFrame) -> tuple:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        features_path = self.artifacts_dir / "engineered_features_with_prophet.csv"
        forecast_path = self.artifacts_dir / "prophet_forecasts.csv"

        df.to_csv(features_path, index=False)
        forecast_df.to_csv(forecast_path, index=False)

        logger.info("Saved engineered_features_with_prophet.csv: %s", df.shape)
        logger.info("Saved prophet_forecasts.csv: %s", forecast_df.shape)
        return features_path, forecast_path

    def run(self) -> tuple:
        df = self._load()
        forecast_df = self._get_product_forecast(df)
        df = df.merge(
            forecast_df[["product_id", "prophet_forecast_demand", "prophet_trend", "prophet_source"]],
            on="product_id",
            how="left",
        )
        self._save(df, forecast_df)
        return df, forecast_df

if __name__ == "__main__":
    pf = ProphetForecasting()
    df, forecast_df = pf.run()
    print(
        df[["product_id", "prophet_forecast_demand", "prophet_trend", "prophet_source"]]
        .drop_duplicates("product_id")
        .head(10)
    )
