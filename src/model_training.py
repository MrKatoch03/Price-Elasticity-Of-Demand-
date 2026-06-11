import json
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
import mlflow
import mlflow.sklearn
from utils.logger import get_logger

logger = get_logger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT   = "price-elasticity-demand"


def _get_project_root() -> Path:
    project_root_env = os.getenv("PROJECT_ROOT")
    if project_root_env:
        return Path(project_root_env)
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT  = _get_project_root()
INPUT_PATH    = PROJECT_ROOT / "artifacts" / "prophet_forecasting" / "engineered_features_with_prophet.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "model_training"

_BASE_FEATURES = [
    "price", "log_price",
    "month", "quarter", "day_of_week", "hour", "is_weekend", "days_since_listed",
    "rolling_demand_7d", "rolling_demand_30d",
    "prophet_trend",
]

TARGET_COL = "elasticity_target"
DATE_COL   = "order_purchase_timestamp"
TEST_FRAC  = 0.2

_XGB_PARAM_DIST = {
    "n_estimators":     [200, 300, 500],
    "learning_rate":    [0.01, 0.05, 0.1],
    "max_depth":        [4, 6, 8],
    "subsample":        [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
}

_LGBM_PARAM_DIST = {
    "n_estimators":     [200, 300, 500],
    "learning_rate":    [0.01, 0.05, 0.1],
    "max_depth":        [4, 6, 8],
    "num_leaves":       [20, 31, 50],
    "subsample":        [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
}


class ModelTraining:
    def __init__(
        self,
        input_path: Path = INPUT_PATH,
        artifacts_dir: Path = ARTIFACTS_DIR,
        test_frac: float = TEST_FRAC,
        n_iter: int = 20,
        cv_splits: int = 3,
        random_state: int = 42,
    ):
        self.input_path = Path(input_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.test_frac = test_frac
        self.n_iter = n_iter
        self.cv_splits = cv_splits
        self.random_state = random_state

    def _load(self) -> pd.DataFrame:
        df = pd.read_csv(self.input_path, parse_dates=[DATE_COL])
        logger.info("Loaded: %s", df.shape)
        return df

    def _prepare_features(self, df: pd.DataFrame) -> tuple:
        df = df.copy()

        before = len(df)
        df = df.dropna(subset=[TARGET_COL])
        dropped = before - len(df)
        logger.info("Dropped %d rows with null %s (%.1f%%)", dropped, TARGET_COL, 100 * dropped / before)

        # Normalise prophet forecast column name
        if "prophet_forecast_demands" in df.columns:
            df = df.rename(columns={"prophet_forecast_demands": "prophet_forecast_demand"})

        # One-hot encode prophet_source (product / category / global)
        if "prophet_source" in df.columns:
            dummies = pd.get_dummies(df["prophet_source"], prefix="prophet_src", drop_first=True)
            df = pd.concat([df, dummies], axis=1)

        feature_cols = _BASE_FEATURES.copy()
        if "prophet_forecast_demand" in df.columns:
            feature_cols.append("prophet_forecast_demand")
        feature_cols += [c for c in df.columns if c.startswith("prophet_src_")]

        feature_cols = [c for c in feature_cols if c in df.columns]
        logger.info("Features (%d): %s", len(feature_cols), feature_cols)
        return df, feature_cols

    def _time_split(self, df: pd.DataFrame) -> tuple:
        df = df.sort_values(DATE_COL).reset_index(drop=True)
        split_idx = int(len(df) * (1 - self.test_frac))
        split_date = df[DATE_COL].iloc[split_idx].strftime("%Y-%m-%d")
        train, test = df.iloc[:split_idx], df.iloc[split_idx:]
        logger.info("Time split at %s — train: %d, test: %d", split_date, len(train), len(test))
        return train, test, split_date
    
    def _tune_xgb(self, X_train: pd.DataFrame, y_train:pd.Series) -> tuple:
        cv = TimeSeriesSplit(n_splits = self.cv_splits)
        search = RandomizedSearchCV(
            XGBRegressor(random_state=self.random_state, n_jobs=-1, eval_metric="rmse"),
            _XGB_PARAM_DIST,
            n_iter=self.n_iter,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            random_state=self.random_state,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        logger.info("Best XGB params: %s", search.best_params_)
        logger.info("Best XGB CV RMSE: %.4f", -search.best_score_)
        return search.best_estimator_, search.best_params_, float(-search.best_score_)
    
    def _tune_lgbm(self, X_train: pd.DataFrame, y_train:pd.Series) -> tuple:
        cv = TimeSeriesSplit(n_splits = self.cv_splits)
        search = RandomizedSearchCV(
            LGBMRegressor(random_state=self.random_state, n_jobs=-1),
            _LGBM_PARAM_DIST,
            n_iter=self.n_iter,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            random_state=self.random_state,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        logger.info("Best LGBM params: %s", search.best_params_)
        logger.info("Best LGBM CV RMSE: %.4f", -search.best_score_)
        return search.best_estimator_, search.best_params_, float(-search.best_score_)
    
    def _save(
            self,
            xgb_model: XGBRegressor,
            lgbm_model: LGBMRegressor,
            xgb_params: dict,
            lgbm_params: dict,
            feature_cols: list,
            split_date: str,
            train_rows: int,
            test_rows: int,
            run_id: str = "",
    ) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(xgb_model, self.artifacts_dir / "xgb_model.joblib")
        joblib.dump(lgbm_model, self.artifacts_dir / "lgbm_model.joblib")

        meta = {
            "xgb_params": xgb_params,
            "lgbm_params": lgbm_params,
            "feature_columns": feature_cols,
            "split_date": split_date,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "mlflow_run_id": run_id,
        }
        with open(self.artifacts_dir / "training_meta.json", "w") as f:
            json.dump(meta, f, indent=4)
        logger.info("Saved models and metadata to %s", self.artifacts_dir)

    def run(self) -> dict:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

        df = self._load()
        df, feature_cols = self._prepare_features(df)
        train, test, split_date = self._time_split(df)

        X_train, y_train = train[feature_cols], train[TARGET_COL]
        X_test,  y_test  = test[feature_cols],  test[TARGET_COL]

        with mlflow.start_run() as active_run:
            mlflow.log_params({
                "test_frac":    self.test_frac,
                "n_iter":       self.n_iter,
                "cv_splits":    self.cv_splits,
                "random_state": self.random_state,
                "n_features":   len(feature_cols),
                "train_rows":   len(train),
                "test_rows":    len(test),
                "split_date":   split_date,
            })

            logger.info("Tuning XGBoost (n_iter=%d, cv=%d)...", self.n_iter, self.cv_splits)
            xgb_model, xgb_params, xgb_cv_rmse = self._tune_xgb(X_train, y_train)
            mlflow.log_params({f"xgb_{k}": v for k, v in xgb_params.items()})
            mlflow.log_metric("xgb_cv_rmse", xgb_cv_rmse)
            mlflow.sklearn.log_model(xgb_model, artifact_path="xgb_model",
                                     registered_model_name="PriceElasticityXGB")

            logger.info("Tuning LightGBM (n_iter=%d, cv=%d)...", self.n_iter, self.cv_splits)
            lgbm_model, lgbm_params, lgbm_cv_rmse = self._tune_lgbm(X_train, y_train)
            mlflow.log_params({f"lgbm_{k}": v for k, v in lgbm_params.items()})
            mlflow.log_metric("lgbm_cv_rmse", lgbm_cv_rmse)
            mlflow.sklearn.log_model(lgbm_model, artifact_path="lgbm_model",
                                     registered_model_name="PriceElasticityLGBM")

            run_id = active_run.info.run_id
            self._save(xgb_model, lgbm_model, xgb_params, lgbm_params,
                       feature_cols, split_date, len(train), len(test), run_id)
            logger.info("MLflow run_id: %s", run_id)

        return {
            "xgb": xgb_model, "xgb_params": xgb_params,
            "lgbm": lgbm_model, "lgbm_params": lgbm_params,
            "feature_cols": feature_cols,
            "X_test": X_test, "y_test": y_test,
            "mlflow_run_id": run_id,
        }


if __name__ == "__main__":
    import yaml
    with open(PROJECT_ROOT / "params.yaml") as f:
        params = yaml.safe_load(f)
    p = params["model_training"]
    mt = ModelTraining(
        test_frac=p["test_size"],
        n_iter=p["n_iter"],
        cv_splits=p["cv_folds"],
        random_state=p["random_state"],
    )
    mt.run()
