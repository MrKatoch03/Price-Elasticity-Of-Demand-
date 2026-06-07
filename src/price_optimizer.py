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


PROJECT_ROOT    = _get_project_root()
FEATURES_PATH   = PROJECT_ROOT / "artifacts" / "feature_engineering" / "engineered_features.csv"
ELASTICITY_PATH = PROJECT_ROOT / "artifacts" / "feature_engineering" / "historical_elasticity.csv"
ARTIFACTS_DIR   = PROJECT_ROOT / "artifacts" / "price_optimization"

class PriceOptimizer:
    def __init__(
            self, 
            feature_path: Path = FEATURES_PATH,
            elasticity_path:Path = ELASTICITY_PATH,
            artifacts_dir: Path = ARTIFACTS_DIR,
            price_range_observed: tuple = (0.70,1.30),
            price_range_imputed: tuple = (0.85,1.15),
            n_steps: int = 61,

    ):
        self.features_path = Path(feature_path)
        self.elasticity_path = Path(elasticity_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.price_range_observed = price_range_observed
        self.price_range_imputed = price_range_imputed
        self.n_steps = n_steps
    
    def _load(self) -> tuple:
        df = pd.read_csv(self.features_path, parse_dates=["order_purchase_timestamp"])
        elasticity_df = pd.read_csv(self.elasticity_path)
        logger.info("Loaded features: %s | elasticity: %s", df.shape, elasticity_df.shape)
        return df, elasticity_df
    
    def _build_product_state(self,df: pd.DataFrame, elasticity_df: pd.DataFrame) -> pd.DataFrame:

        df_sorted = df.sort_values("order_purchase_timestamp")
        latest = (
            df_sorted.groupby("product_id")
            .last()
            .reset_index()[["product_id","price","rolling_demand_30d","product_category_name"]]
            .rename(columns={
                "price": "current_price",
                "rolling_demand_30d": "current_demand",
            })
        )

        state = latest.merge(elasticity_df,on="product_id", how="inner")
        logger.info("Product state built: %d products", len(state))
        return state
    

    def _optimize_row(self, row:pd.Series) ->dict:
        p0 = row["current_price"]
        d0 = row["current_demand"]
        e = row["historical_elasticity"]
        is_imputed = bool(row["elasticity_is_imputed"])

        if p0<= 0 or d0 <=0:
            return {
                "optimal_price": p0,
                "price_change_pct": 0.0,
                "predicted_demand": d0,
                "expected_revenue": p0 * d0,
                "current_revenue": p0 * d0,
                "revenue_lift_pct": 0.0,
            }
        
        low, high = self.price_range_imputed if is_imputed else self.price_range_observed
        candidate_prices = np.linspace(p0 * low, p0 * high, self.n_steps)

        pct_changes = (candidate_prices - p0 )/p0
        demand_factors = 1.0 + e * pct_changes
        demands = np.clip(d0 * demand_factors, 0.0, None)
        revenues = candidate_prices * demands

        best_idx = int(np.argmax(revenues))
        p_opt = float(candidate_prices[best_idx])
        d_opt = float(demands[best_idx])
        rev_opt = float(revenues[best_idx])
        rev_curr = float(p0*d0)

        return {
            "optimal_price":    p_opt,
            "price_change_pct": round(100.0 * (p_opt - p0) / p0, 2),
            "predicted_demand": round(d_opt, 4),
            "expected_revenue": round(rev_opt, 4),
            "current_revenue":  round(rev_curr, 4),
            "revenue_lift_pct": round(100.0 * (rev_opt - rev_curr) / max(rev_curr, 1e-9), 2),
        }
    
    def _optimize_all(self, state: pd.DataFrame) -> pd.DataFrame:
        records = []

        for _, row in state.iterrows():
            opt = self._optimize_row(row)
            records.append({
                "product_id":          row["product_id"],
                "product_category_name": row["product_category_name"],
                "current_price":       round(row["current_price"], 4),
                "current_demand":      round(row["current_demand"], 4),
                "historical_elasticity": round(row["historical_elasticity"], 4),
                "elasticity_class":    row["elasticity_class"],
                "elasticity_is_imputed": bool(row["elasticity_is_imputed"]),
                **opt,
            })

        results = pd.DataFrame(records)
        logger.info(
            "Optimisation done. Avg revenue lift: %.2f%% | Products raising price: %d | lowering: %d",
            results["revenue_lift_pct"].mean(),
            (results["price_change_pct"] > 0).sum(),
            (results["price_change_pct"] < 0).sum(),
        )
        return results
    def _save(self, results: pd.DataFrame) -> Path:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        out = self.artifacts_dir / "price_recommendations.csv"
        results.to_csv(out, index=False)
        logger.info("Saved price_recommendations.csv: %s", results.shape)
        return out
    def run(self) -> pd.DataFrame:
        df, elasticity_df = self._load()
        state = self._build_product_state(df, elasticity_df)
        results = self._optimize_all(state)
        self._save(results)
        return results


if __name__ == "__main__":
    import yaml
    with open(PROJECT_ROOT / "params.yaml") as f:
        params = yaml.safe_load(f)
    p = params["price_optimizer"]
    po = PriceOptimizer(
        price_range_observed=tuple(p["price_range_observed"]),
        price_range_imputed=tuple(p["price_range_imputed"]),
        n_steps=p["n_steps"],
    )
    results = po.run()
    print(results[
        ["product_id", "current_price", "optimal_price",
         "price_change_pct", "revenue_lift_pct", "elasticity_class"]
    ].head(10).to_string(index=False))
    



    





