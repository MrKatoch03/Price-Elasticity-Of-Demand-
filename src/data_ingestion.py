import os
from pathlib import Path

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

COLUMNS_TO_DROP = [
    "shipping_limit_date",
    "freight_value",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "product_name_lenght",
    "product_description_lenght",
    "product_photos_qty",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]

VALID_ORDER_STATUSES = ["delivered", "shipped", "invoiced"]

def get_project_root() -> Path:
    """Get project root dynamically, works in both dev and deployment."""
    project_root_env = os.getenv("PROJECT_ROOT")
    if project_root_env:
        return Path(project_root_env)

    current_file = Path(__file__).resolve()
    src_dir = current_file.parent
    project_root = src_dir.parent
    return project_root

PROJECT_ROOT = get_project_root()
DATASET_DIR = PROJECT_ROOT / "Dataset"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "data_ingestion"

logger.info(f"Project root: {PROJECT_ROOT}")
logger.info(f"Dataset directory: {DATASET_DIR}")


class DataIngestion:
    def __init__(self, dataset_dir: str | Path = DATASET_DIR, valid_statuses: list | None = None):
        self.dataset_dir = Path(dataset_dir)
        self.valid_statuses = valid_statuses or VALID_ORDER_STATUSES

    def _load_csvs(self):
        order_items = pd.read_csv(
            self.dataset_dir / "olist_order_items_dataset.csv"
        )
        orders = pd.read_csv(self.dataset_dir / "olist_orders_dataset.csv")
        products = pd.read_csv(self.dataset_dir / "olist_products_dataset.csv")

        logger.info(
            "Loaded: order_items=%s, orders=%s, products=%s",
            order_items.shape,
            orders.shape,
            products.shape,
        )
        return order_items, orders, products

    def _merge_datasets(self, order_items, orders, products):
        df = (
            order_items.merge(orders, on="order_id", how="inner")
            .merge(products, on="product_id", how="inner")
        )
        logger.info("Merged dataset shape: %s", df.shape)
        return df

    def _clean(self, df):
        existing_cols = [c for c in COLUMNS_TO_DROP if c in df.columns]
        df = df.drop(columns=existing_cols)

        df = df.dropna(subset=["product_category_name"])
        df = df[df["order_status"].isin(self.valid_statuses)]
        df = df.reset_index(drop=True)

        logger.info("Cleaned dataset shape: %s", df.shape)
        return df

    def _save(self, df: pd.DataFrame, artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        output_path = artifacts_dir / "cleaned_data.csv"
        df.to_csv(output_path, index=False)
        logger.info("Saved cleaned data to: %s", output_path)
        return output_path

    def run(self):
        order_items, orders, products = self._load_csvs()
        df = self._merge_datasets(order_items, orders, products)
        df = self._clean(df)
        self._save(df)
        return df


if __name__ == "__main__":
    import yaml
    with open(PROJECT_ROOT / "params.yaml") as f:
        params = yaml.safe_load(f)
    ingestion = DataIngestion(valid_statuses=params["data_ingestion"]["valid_statuses"])
    df = ingestion.run()
    print(df.head())
