import pandas as pd
import pytest

from src.train import build_rfm, clean_transactions, fit_segmentation


def sample_transactions():
    return pd.DataFrame(
        [
            ["10001", 2, "2021-01-01", 10.0, 101],
            ["10002", 1, "2021-01-05", 20.0, 101],
            ["10003", 3, "2021-01-02", 5.0, 102],
            ["10004", 2, "2021-01-10", 8.0, 103],
            ["10005", 4, "2021-01-12", 3.0, 104],
            ["C10006", 1, "2021-01-13", 9.0, 105],
            ["10007", -1, "2021-01-14", 9.0, 106],
        ],
        columns=["InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"],
    )


def test_cleaning_removes_cancelled_and_non_positive_rows():
    clean = clean_transactions(sample_transactions())
    assert len(clean) == 5
    assert not clean["InvoiceNo"].str.startswith("C").any()
    assert (clean["Quantity"] > 0).all()
    assert (clean["UnitPrice"] > 0).all()


def test_rfm_calculation():
    rfm = build_rfm(clean_transactions(sample_transactions()))
    row = rfm.loc[rfm["CustomerID"] == 101].iloc[0]
    assert row["Frequency"] == 2
    assert row["Monetary"] == 40.0
    assert row["Recency"] == 8


def test_fit_segmentation_is_deterministic_and_validates_cluster_count():
    rfm = pd.DataFrame(
        {
            "CustomerID": range(10),
            "Recency": [1, 2, 3, 4, 40, 41, 42, 43, 20, 21],
            "Frequency": [20, 18, 22, 19, 1, 2, 1, 3, 8, 9],
            "Monetary": [500, 450, 520, 480, 10, 12, 9, 15, 100, 120],
        }
    )
    a, _, _, metrics_a, _ = fit_segmentation(rfm, n_clusters=3, random_state=42)
    b, _, _, metrics_b, _ = fit_segmentation(rfm, n_clusters=3, random_state=42)
    assert a["Cluster"].tolist() == b["Cluster"].tolist()
    assert metrics_a["n_customers"] == 10
    assert metrics_a["n_clusters"] == 3
    assert metrics_a["silhouette_score"] is not None
    with pytest.raises(ValueError):
        fit_segmentation(rfm, n_clusters=10)
