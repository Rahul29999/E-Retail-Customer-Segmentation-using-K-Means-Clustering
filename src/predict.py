"""Assign customer segments to a new transaction extract using saved artifacts."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd

try:
    from .train import build_rfm, clean_transactions, load_transactions
except ImportError:  # Support `python src/predict.py` as well as module execution.
    from train import build_rfm, clean_transactions, load_transactions

LOGGER = logging.getLogger("customer_segmentation.predict")


def score_transactions(
    input_path: str | Path,
    model_path: str | Path = "artifacts/segmentation_pipeline.joblib",
    output_path: str | Path = "artifacts/scored_customers.csv",
) -> pd.DataFrame:
    """Create customer RFM features, scale and assign fitted KMeans labels."""
    artifact_path = Path(model_path)
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {artifact_path}. Train the model first."
        )
    bundle = joblib.load(artifact_path)
    scaler = bundle["scaler"]
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    transactions = clean_transactions(load_transactions(input_path))
    rfm = build_rfm(transactions)
    scaled = scaler.transform(rfm[feature_columns].astype(float))
    rfm["Cluster"] = model.predict(scaled)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rfm.to_csv(destination, index=False)
    LOGGER.info("Saved %s customer scores to %s", len(rfm), destination)
    return rfm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="New CSV/XLSX transaction extract")
    parser.add_argument("--model", default="artifacts/segmentation_pipeline.joblib")
    parser.add_argument("--output", default="artifacts/scored_customers.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        score_transactions(args.input, args.model, args.output)
    except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
