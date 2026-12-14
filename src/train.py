"""Train a customer segmentation pipeline from online-retail transactions.

Input columns expected:
InvoiceNo, StockCode, Description, Quantity, InvoiceDate,
UnitPrice, CustomerID, Country

The pipeline creates customer-level RFM features, fits a StandardScaler and
KMeans model, evaluates silhouette score, writes cluster profiles and plots,
and persists model artifacts for scoring future transaction extracts.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger("customer_segmentation")
RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]
REQUIRED_COLUMNS = {"InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load CSV or Excel transaction data and validate its schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Place Online Retail.xlsx in data/ "
            "or pass --input with the correct path."
        )
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    elif suffix == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("Supported input formats are .xlsx, .xls and .csv.")

    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return frame


def clean_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic transaction-level data quality rules.

    Drops rows without customer, invoice, date, quantity or unit price;
    excludes credit/cancelled invoices (InvoiceNo begins with 'C');
    keeps strictly positive quantities and prices; removes exact duplicates.
    """
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Input frame is missing required columns: {missing}")

    data = frame.copy()
    data = data.dropna(subset=list(REQUIRED_COLUMNS))
    data["InvoiceNo"] = data["InvoiceNo"].astype(str).str.strip()
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data["CustomerID"] = pd.to_numeric(data["CustomerID"], errors="coerce")
    data = data.dropna(subset=["Quantity", "UnitPrice", "InvoiceDate", "CustomerID"])
    data = data[~data["InvoiceNo"].str.upper().str.startswith("C")]
    data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)]
    data = data.drop_duplicates().copy()
    if data.empty:
        raise ValueError("No valid purchase transactions remain after cleaning.")
    data["CustomerID"] = data["CustomerID"].astype("int64")
    data["TotalAmount"] = data["Quantity"] * data["UnitPrice"]
    if not np.isfinite(data["TotalAmount"]).all():
        raise ValueError("Transaction totals contain non-finite values.")
    return data


def build_rfm(
    transactions: pd.DataFrame, reference_date: str | pd.Timestamp | None = None
) -> pd.DataFrame:
    """Aggregate transactions into one row per customer using RFM metrics."""
    if transactions.empty:
        raise ValueError("Cannot build RFM features from an empty transaction set.")
    data = transactions.copy()
    if "TotalAmount" not in data:
        data["TotalAmount"] = data["Quantity"] * data["UnitPrice"]
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data = data.dropna(subset=["CustomerID", "InvoiceNo", "InvoiceDate", "TotalAmount"])
    if data.empty:
        raise ValueError("No valid transactions available for RFM aggregation.")

    if reference_date is None:
        ref = data["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    else:
        ref = pd.Timestamp(reference_date)
        if ref.tz is not None:
            ref = ref.tz_localize(None)
    if ref <= data["InvoiceDate"].max():
        raise ValueError("reference_date must be later than the latest transaction.")

    rfm = (
        data.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
        )
    )
    rfm["Recency"] = (ref - rfm["LastPurchase"]).dt.days
    rfm = rfm[["CustomerID", *RFM_COLUMNS]]
    if (rfm[RFM_COLUMNS] < 0).any().any():
        raise ValueError("RFM values must be non-negative.")
    rfm = rfm.replace([np.inf, -np.inf], np.nan).dropna(subset=RFM_COLUMNS)
    rfm = rfm[rfm["Monetary"] > 0].reset_index(drop=True)
    if rfm.empty:
        raise ValueError("No customers with positive monetary value remain.")
    return rfm


def fit_segmentation(
    rfm: pd.DataFrame, n_clusters: int = 5, random_state: int = 42, n_init: int = 20
):
    """Fit feature scaler and KMeans; return labels, fitted objects and metrics."""
    if not set(RFM_COLUMNS).issubset(rfm.columns):
        raise ValueError(f"RFM data must contain columns: {RFM_COLUMNS}")
    if not isinstance(n_clusters, int) or n_clusters < 2:
        raise ValueError("n_clusters must be an integer >= 2.")
    if len(rfm) <= n_clusters:
        raise ValueError(
            f"Need more customers than clusters; got {len(rfm)} customers "
            f"and {n_clusters} clusters."
        )
    features = rfm[RFM_COLUMNS].astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("RFM features contain non-finite values.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(
        n_clusters=n_clusters, random_state=random_state, n_init=n_init
    )
    labels = model.fit_predict(scaled)
    score = float(silhouette_score(scaled, labels)) if len(set(labels)) > 1 else None
    metrics = {
        "n_customers": int(len(rfm)),
        "n_clusters": int(n_clusters),
        "inertia": float(model.inertia_),
        "silhouette_score": score,
        "random_state": int(random_state),
        "n_init": int(n_init),
    }
    result = rfm.copy()
    result["Cluster"] = labels
    return result, scaler, model, metrics, scaled


def write_outputs(
    result: pd.DataFrame,
    scaled: np.ndarray,
    scaler: StandardScaler,
    model: KMeans,
    metrics: dict,
    output_dir: str | Path,
) -> None:
    """Write scoring artifacts, cluster summaries and diagnostic plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    profile = (
        result.groupby("Cluster")
        .agg(
            CustomerCount=("CustomerID", "count"),
            RecencyMean=("Recency", "mean"),
            FrequencyMean=("Frequency", "mean"),
            MonetaryMean=("Monetary", "mean"),
            RecencyMedian=("Recency", "median"),
            FrequencyMedian=("Frequency", "median"),
            MonetaryMedian=("Monetary", "median"),
        )
        .reset_index()
    )
    profile.to_csv(out / "cluster_profiles.csv", index=False)
    result.to_csv(out / "customer_segments.csv", index=False)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {
            "scaler": scaler,
            "model": model,
            "feature_columns": RFM_COLUMNS,
            "model_version": 1,
        },
        out / "segmentation_pipeline.joblib",
    )

    # PCA is used only for a two-dimensional diagnostic visualization.
    if len(result) >= 2:
        components = PCA(n_components=2, random_state=42).fit_transform(scaled)
        fig, ax = plt.subplots(figsize=(9, 6))
        scatter = ax.scatter(
            components[:, 0], components[:, 1],
            c=result["Cluster"], cmap="tab10", alpha=0.65, s=16
        )
        ax.set_title("Customer Segments — PCA Projection")
        ax.set_xlabel("Principal component 1")
        ax.set_ylabel("Principal component 2")
        fig.colorbar(scatter, ax=ax, label="Cluster")
        fig.tight_layout()
        fig.savefig(out / "customer_segments_pca.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, feature in zip(axes, RFM_COLUMNS):
        result.boxplot(column=feature, by="Cluster", ax=ax, grid=False)
        ax.set_title(f"{feature} by cluster")
        ax.set_xlabel("Cluster")
    fig.suptitle("RFM Cluster Profiles")
    fig.tight_layout()
    fig.savefig(out / "rfm_cluster_profiles.png", dpi=160)
    plt.close(fig)


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    n_clusters: int = 5,
    random_state: int = 42,
) -> dict:
    raw = load_transactions(input_path)
    LOGGER.info("Loaded %s transaction rows.", len(raw))
    clean = clean_transactions(raw)
    LOGGER.info("Retained %s valid purchase rows.", len(clean))
    rfm = build_rfm(clean)
    LOGGER.info("Built RFM features for %s customers.", len(rfm))
    result, scaler, model, metrics, scaled = fit_segmentation(
        rfm, n_clusters=n_clusters, random_state=random_state
    )
    write_outputs(result, scaled, scaler, model, metrics, output_dir)
    LOGGER.info("Training complete. Metrics: %s", metrics)
    return metrics


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/Online Retail.xlsx")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--n-clusters", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        run_pipeline(
            args.input, args.output_dir,
            n_clusters=args.n_clusters, random_state=args.random_state
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
