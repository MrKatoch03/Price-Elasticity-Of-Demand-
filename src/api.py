import os 
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))



import joblib
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from utils.logger import get_logger

logger = get_logger(__name__)

def _get_project_root() -> Path:
    project_root_env = os.getenv("PROJECT_ROOT")
    if project_root_env:
        return Path(project_root_env)
    return Path(__file__).resolve().parent.parent


def _get_artifacts_root() -> Path:
    """
    Resolves the base directory where the artifact files are expected.

    Local dev: ARTIFACTS_ROOT unset -> PROJECT_ROOT / artifacts (unchanged)
    K8s / prod : set ARTIFACTS_ROOT = /tmp/artifacts - S3 files are downloaded there

    """
    override = os.getenv("ARTIFACTS_ROOT")
    if override:
        return Path(override)
    return _get_project_root() / "artifacts"

# S3 artifact download (k8s / prod only)

def _maybe_download_from_s3(artifacts_root: Path) -> None:
    """
    Downloads all model artifacts from S3 when ARTIFACTS_S3_BUCKET is set.
    No-ops silently in local development (env var absent).

    Required env vars (K8s / prod only):
        ARTIFACTS_S3_BUCKET  — bucket name, no s3:// prefix
        ARTIFACTS_S3_PREFIX  — key prefix, default: price-elasticity/artifacts

    Expected S3 layout (mirrors local artifacts/ structure):
        <prefix>/price_optimization/price_recommendations.csv
        <prefix>/feature_engineering/historical_elasticity.csv
        <prefix>/model_training/training_meta.json
        <prefix>/model_training/xgb_model.joblib
        <prefix>/model_training/lgbm_model.joblib

    Authentication is handled automatically via the pod's IRSA IAM role —
    no credentials are embedded in code or config.
    """
    bucket = os.getenv("ARTIFACTS_S3_BUCKET")
    if not bucket:
        return
    
    try:
        import boto3
        from botocore.exceptions import ClientError
    except ImportError:
        raise RuntimeError(
            "boto3 is required when ARTIFACTS_S3_BUCKET is set. "
            "Add boto3 to requirements.txt."
        )
    
    prefix = os.getenv("ARTIFACTS_S3_PREFIX","price-elasticity/artifacts").rstrip("/")
    s3 = boto3.client('s3')

    artifacts_keys = [
        "price_optimization/price_recommendations.csv",
        "feature_engineering/historical_elasticity.csv",
        "model_training/training_meta.json",
        "model_training/xgb_model.joblib",
        "model_training/lgbm_model.joblib",
    ]

    for relative_key in artifacts_keys:
        s3_key = f"{prefix}/{relative_key}"
        local_path = artifacts_root / relative_key
        local_path.parent.mkdir(parents=True, exist_ok=True)

        if local_path.exists():
            logger.info("Artifact cached, skipping: %s",local_path.name)
            continue

        logger.info("Downloading s3://%s/%s", bucket,s3_key)
        try:
            s3.download_file(bucket, s3_key, str(local_path))
        except ClientError as e:
            raise RuntimeError(
                f"Failed to download s3://{bucket}/{s3_key}: {e}"
            ) from e
    logger.info("S3 artifact sync complete.")
        
        

ARTIFACTS_ROOT       = _get_artifacts_root()
RECOMMENDATIONS_PATH = ARTIFACTS_ROOT / "price_optimization" / "price_recommendations.csv"
ELASTICITY_PATH      = ARTIFACTS_ROOT / "feature_engineering" / "historical_elasticity.csv"
MODEL_DIR            = ARTIFACTS_ROOT / "model_training"


class AppState:
    recommendations: pd.DataFrame = None
    elasticity: pd.DataFrame = None
    xgb_model: joblib = None
    lgbm_model: joblib = None
    feature_cols: list = []
    split_date: str = ""

state = AppState()

@asynccontextmanager
async def lifespan(app:FastAPI):
    logger.info("Loading artifacts...")

    _maybe_download_from_s3(ARTIFACTS_ROOT)

    missing = [
        p for p in [
            RECOMMENDATIONS_PATH,
            ELASTICITY_PATH,
            MODEL_DIR / "training_meta.json",
            MODEL_DIR / "xgb_model.joblib",
            MODEL_DIR / "lgbm_model.joblib",    
        ]
        if not p.exists()
    ]
    if missing:
        raise RuntimeError(
            f"Missing artifacts: {[str(p) for p in missing]}."
            "Run 'devc repro' locally, or check ARTIFACTS_S3_BUCKET in K8s."
        )
    state.recommendations = pd.read_csv(RECOMMENDATIONS_PATH).set_index("product_id")
    state.elasticity = pd.read_csv(ELASTICITY_PATH).set_index("product_id")

    with open(MODEL_DIR / "training_meta.json") as f:
        meta = json.load(f)
    
    state.feature_cols = meta["feature_columns"]
    state.split_date = meta["split_date"]

    state.xgb_model = joblib.load(MODEL_DIR/"xgb_model.joblib")
    state.lgbm_model = joblib.load(MODEL_DIR/"lgbm_model.joblib")

    logger.info("Ready - %d products, split_date= %s", len(state.recommendations), state.split_date)
    yield 


app = FastAPI(
    title="Price Elasticity API",
    description="Optimal price recommendations powered by XGBoost + LightGBM",
    version="1.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------
# Schemas
# ------------------------------------------------------------------

class RecommendationResponse(BaseModel):
    product_id: str
    product_category_name: str
    current_price: float
    optimal_price: float
    price_change_pct: float
    predicted_demand: float
    expected_revenue: float
    current_revenue: float
    revenue_lift_pct: float
    historical_elasticity: float
    elasticity_class: str
    elasticity_is_imputed: bool
    confidence: str


class PredictRequest(BaseModel):
    price: float
    log_price: float | None = None
    month: int
    quarter: int
    day_of_week: int
    hour: int
    is_weekend: int
    days_since_listed: int
    rolling_demand_7d: float
    rolling_demand_30d: float
    prophet_trend: float
    prophet_forecast_demand: float | None = None


class PredictResponse(BaseModel):
    xgb_elasticity: float
    lgbm_elasticity: float
    ensemble_elasticity: float
    elasticity_class: str


class HealthResponse(BaseModel):
    status: str
    products_loaded: int
    split_date: str


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _classify(e: float) -> str:
    if e < -1:       return "elastic"
    if -1 <= e <= 0: return "inelastic"
    return "positive"


def _confidence(is_imputed: bool) -> str:
    return "low" if is_imputed else "high"


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        products_loaded=len(state.recommendations),
        split_date=state.split_date,
    )


@app.get("/recommend/{product_id}", response_model=RecommendationResponse)
def recommend(product_id: str):
    if product_id not in state.recommendations.index:
        raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")

    row = state.recommendations.loc[product_id]
    is_imputed = bool(row["elasticity_is_imputed"])

    return RecommendationResponse(
        product_id=product_id,
        product_category_name=str(row["product_category_name"]),
        current_price=float(row["current_price"]),
        optimal_price=float(row["optimal_price"]),
        price_change_pct=float(row["price_change_pct"]),
        predicted_demand=float(row["predicted_demand"]),
        expected_revenue=float(row["expected_revenue"]),
        current_revenue=float(row["current_revenue"]),
        revenue_lift_pct=float(row["revenue_lift_pct"]),
        historical_elasticity=float(row["historical_elasticity"]),
        elasticity_class=str(row["elasticity_class"]),
        elasticity_is_imputed=is_imputed,
        confidence=_confidence(is_imputed),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    row = req.model_dump()

    if row["log_price"] is None:
        row["log_price"] = float(np.log1p(row["price"]))
    if row["prophet_forecast_demand"] is None:
        row["prophet_forecast_demand"] = 0.0

    X = pd.DataFrame([row])
    for col in state.feature_cols:
        if col not in X.columns:
            X[col] = 0.0
    X = X[state.feature_cols]

    xgb_e  = float(state.xgb_model.predict(X)[0])
    lgbm_e = float(state.lgbm_model.predict(X)[0])
    ens_e  = round((xgb_e + lgbm_e) / 2, 4)

    return PredictResponse(
        xgb_elasticity=round(xgb_e, 4),
        lgbm_elasticity=round(lgbm_e, 4),
        ensemble_elasticity=ens_e,
        elasticity_class=_classify(ens_e),
    )


@app.get("/products")
def list_products():
    return {
        "count": len(state.recommendations),
        "products": state.recommendations.reset_index()[
            ["product_id", "product_category_name"]
        ].to_dict(orient="records"),
    }


@app.get("/elasticity/{product_id}")
def elasticity(product_id: str):
    if product_id not in state.elasticity.index:
        raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")

    row = state.elasticity.loc[product_id]
    return {
        "product_id": product_id,
        "historical_elasticity": float(row["historical_elasticity"]),
        "elasticity_class": str(row["elasticity_class"]),
        "elasticity_is_imputed": bool(row["elasticity_is_imputed"]),
        "confidence": _confidence(bool(row["elasticity_is_imputed"])),
    }


# ------------------------------------------------------------------
# Entrypoint
# ------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=False)



