import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from utils.logger import get_logger

logger = get_logger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

def _get_project_root() -> Path:
    project_root_env = os.getenv("PROJECT_ROOT")
    if project_root_env:
        return Path(project_root_env)
    return Path(__file__).resolve().parent.parent

PROJECT_ROOT = _get_project_root()
INPUT_PATH = PROJECT_ROOT / "artifacts" / "prophet_forecasting" / "engineered_features_with_prophet.csv"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "model_training"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

DATE_COL = "order_purchase_timestamp"
TARGET_COL = "elasticity_target"

class Evaluation:
    def __init__(
            self, 
            input_path:Path = INPUT_PATH,
            model_dir:Path = MODEL_DIR,
            artifacts_dir:Path = ARTIFACTS_DIR,
    ):
        self.input_path = Path(input_path)
        self.model_dir = Path(model_dir)
        self.artifacts_dir = Path(artifacts_dir)
    
    def _load(self) -> tuple:
        df = pd.read_csv(self.input_path, parse_dates = [DATE_COL])
        with open(self.model_dir / "training_meta.json") as f:
            meta = json.load(f)
        
        xgb_model = joblib.load(self.model_dir / "xgb_model.joblib")
        lgbm_model = joblib.load(self.model_dir / "lgbm_model.joblib")
        logger.info("Loaded data %s and models", df.shape)
        return df, meta, xgb_model, lgbm_model
    
    def _prepare_test(self,df: pd.DataFrame, meta:dict) -> tuple:
        df = df.copy()
        df = df.dropna(subset=[TARGET_COL])

        if "prophet_forecast_demands" in df.columns:
            df = df.rename(columns={"prophet_forecast_demands": "prophet_forecast_demand"})

        if "prophet_source" in df.columns:
            dummies = pd.get_dummies(df['prophet_source'],prefix = 'prophet_src', drop_first=True)
            df = pd.concat([df,dummies], axis=1)

        df = df.sort_values(DATE_COL).reset_index(drop=True)
        split_date = pd.Timestamp(meta["split_date"])
        test = df[df[DATE_COL] >= split_date].copy().reset_index(drop=True)
        logger.info("Test rows: %d (>= %s)", len(test), meta['split_date'])

        feature_cols = meta['feature_columns']
        for col in feature_cols:
            if col not in test.columns:
                test[col] = 0.0

        return test, feature_cols
    
    def _rmse (self, y_true:np.ndarray, y_pred:np.ndarray) -> float:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    
    def _mape(self, y_true:np.ndarray, y_pred:np.ndarray) -> float:
        nonzero = y_true != 0
        if nonzero.sum() == 0:
            return float("nan")
        return float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / np.abs(y_true[nonzero])))*100)
    
    def _metrics_block(self, y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict:
        return {
            f"{label}_rmse":self._rmse(y_true, y_pred),
            f"{label}_mape": self._mape(y_true, y_pred),
            f"{label}_n": int(len(y_true))
        }
    
    def _evaluate_model(
            self, 
            model, 
            X_test: pd.DataFrame,
            y_test: np.ndarray,
            imputed_mask:np.ndarray,
            name:str,
    ) -> tuple:
        y_pred = model.predict(X_test)
        results = self._metrics_block(y_test, y_pred, f"{name}_all")

        if imputed_mask is not None:
            obs = ~imputed_mask
            if obs.sum() > 0:
                results.update(self._metrics_block(y_test[obs], y_pred[obs], f"{name}_observed"))
             
            if imputed_mask.sum() > 0:
                results.update(self._metrics_block(y_test[imputed_mask], y_pred[imputed_mask], f"{name}_imputed"))

        logger.info(
            "%s | All  RMSE=%.4f  MAPE=%.2f%% | Observed RMSE=%.4f | Imputed RMSE=%.4f",
            name.upper(),
            results.get(f"{name}_all_rmse", float("nan")),
            results.get(f"{name}_all_mape", float("nan")),
            results.get(f"{name}_observed_rmse", float("nan")),
            results.get(f"{name}_imputed_rmse", float("nan")),
        )
        return results, y_pred
    
    def _save(
            self, 
            report: dict,
            xgb_preds: np.ndarray,
            lgbm_preds: np.ndarray,
            test: pd.DataFrame
    ) -> None:

        self.artifacts_dir.mkdir(parents=True, exist_ok = True)

        with open(self.artifacts_dir / "evaluation_report.json", "w") as f:
            json.dump(report, f, indent=2)

        keep_cols = ["product_id", DATE_COL, TARGET_COL]
        if "elasticity_is_imputed" in test.columns:
            keep_cols.append("elasticity_is_imputed")

        preds_df = test[keep_cols].copy()
        preds_df["xgb_pred"]   = xgb_preds
        preds_df["lgbm_pred"]  = lgbm_preds
        preds_df["xgb_error"]  = (preds_df["xgb_pred"]  - preds_df[TARGET_COL]).abs()
        preds_df["lgbm_error"] = (preds_df["lgbm_pred"] - preds_df[TARGET_COL]).abs()
        preds_df.to_csv(self.artifacts_dir / "predictions.csv", index=False)

        logger.info("Saved evaluation report.json + predictions.csv -> %s", self.artifacts_dir)

    
    def run(self) -> dict:
        df, meta, xgb_model, lgbm_model = self._load()
        test, feature_cols = self._prepare_test(df,meta)

        X_test = test[feature_cols]
        y_test = test[TARGET_COL].to_numpy()

        imputed_mask = None

        if 'elasticity_is_imputed' in test.columns:
            imputed_mask = test["elasticity_is_imputed"].astype(bool).to_numpy()

        xgb_results,  xgb_preds  = self._evaluate_model(xgb_model,  X_test, y_test, imputed_mask, "xgb")
        lgbm_results, lgbm_preds = self._evaluate_model(lgbm_model, X_test, y_test, imputed_mask, "lgbm")

        report = {
            "split_date":      meta["split_date"],
            "test_rows":       len(test),
            "feature_columns": feature_cols,
            **xgb_results,
            **lgbm_results,
        }
        self._save(report, xgb_preds, lgbm_preds, test)

        run_id = meta.get("mlflow_run_id", "")
        if run_id:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            numeric_metrics = {k: v for k, v in report.items() if isinstance(v, (int, float))}
            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics(numeric_metrics)
            logger.info("Logged %d test metrics to MLflow run %s", len(numeric_metrics), run_id)
        else:
            logger.warning("No mlflow_run_id in training_meta.json — skipping MLflow logging")

        return report
    

if __name__ == "__main__":
    ev = Evaluation()
    report = ev.run()
    print(json.dumps(report, indent = 2))
    
    









    

