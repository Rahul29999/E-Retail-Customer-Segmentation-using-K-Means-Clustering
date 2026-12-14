# E-Retail Customer Segmentation using RFM Analysis and K-Means

<p align="center">
  <b>Customer Analytics · RFM Feature Engineering · Unsupervised Learning · Reproducible ML</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-KMeans-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-data%20processing-150458?logo=pandas&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-pytest-0A9EDC">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

A reproducible customer-segmentation project that converts online-retail transaction
history into customer-level **Recency, Frequency and Monetary (RFM)** features,
fits a **K-Means** clustering model, profiles the resulting groups, and saves
artifacts that can be reused to score another transaction extract.

This repository contains the original exploratory notebook and a separate
command-line pipeline for repeatable training and scoring.

---

## Contents

- [Project overview](#project-overview)
- [Business objective](#business-objective)
- [Dataset and schema](#dataset-and-schema)
- [Methodology](#methodology)
- [Repository structure](#repository-structure)
- [Environment setup](#environment-setup)
- [Run the pipeline](#run-the-pipeline)
- [Outputs and model artifacts](#outputs-and-model-artifacts)
- [Scoring new transactions](#scoring-new-transactions)
- [Evaluation and interpretation](#evaluation-and-interpretation)
- [Original notebook findings](#original-notebook-findings)
- [Engineering practices and limitations](#engineering-practices-and-limitations)
- [Tests and CI](#tests-and-ci)
- [Future improvements](#future-improvements)
- [License](#license)

## Project overview

Customer segmentation groups customers with similar purchasing patterns so that
retail teams can design more relevant retention, loyalty, reactivation and
cross-selling initiatives. This project uses transaction-level online-retail data
to build one RFM record per customer and applies K-Means to the three behavioral
features.

The model is unsupervised: it discovers groups from the input data and does not
predict a predefined customer category or customer lifetime value.

## Business objective

The workflow is designed to help analysts:

- distinguish recent, frequent and high-spend customers from less-engaged groups;
- compare segments using mean and median RFM statistics;
- produce customer-level segment assignments for downstream analysis; and
- repeat the same fitted transformation and clustering steps on a later extract.

Segment labels are algorithmic cluster IDs, not permanent customer identities.
Their business meaning must be assigned by inspecting the current cluster profile.

## Dataset and schema

The original notebook loads `Online Retail.xlsx` from a Kaggle input directory.
The notebook attachment does not include the underlying Excel dataset. Obtain the
dataset from a source you are authorized to use and place it at
`data/Online Retail.xlsx`, or pass another CSV/XLSX path to the CLI.

Required columns:

| Column | Meaning | Usage |
|---|---|---|
| `InvoiceNo` | Invoice / transaction identifier | Frequency and cancellation filtering |
| `Quantity` | Units purchased | Monetary calculation |
| `InvoiceDate` | Transaction timestamp | Recency calculation |
| `UnitPrice` | Unit price | Monetary calculation |
| `CustomerID` | Customer identifier | Customer-level aggregation |

The standard Online Retail extract may also include `StockCode`, `Description`
and `Country`; these fields are not used as clustering features in the RFM model.

**Privacy:** Do not commit private customer-level or transaction-level data to a
public repository. The `.gitignore` excludes files under `data/` except its
documentation and placeholder.

## Methodology

### 1. Data validation and cleaning

The runnable pipeline validates the required schema, parses dates and numeric
fields, removes rows missing required values, removes exact duplicate rows,
excludes cancellation invoices whose invoice number begins with `C`, and retains
strictly positive quantities and unit prices. It then calculates:

`TotalAmount = Quantity × UnitPrice`

These transaction filters make the CLI pipeline explicit and repeatable. They
are a production-oriented refinement of the original notebook's prose; the
original notebook's executable cells do not implement every stated cleaning rule.

### 2. RFM feature engineering

One row is created per customer:

- **Recency:** days between the reference date and the customer's latest purchase.
- **Frequency:** number of distinct invoices for the customer.
- **Monetary:** sum of line-item `Quantity × UnitPrice` for the customer.

When training, the reference date is set to midnight on the day after the latest
valid transaction date. For scoring, the same rule is applied to the supplied
scoring extract. This means Recency is relative to each extract; for operational
longitudinal use, pass a fixed business reference date and keep it consistent
across scoring runs (the underlying helper supports a reference date).

### 3. Scaling and clustering

The three RFM columns are standardized with `StandardScaler`, then fitted using
scikit-learn `KMeans`. The default configuration is five clusters and a fixed
random seed (`42`) for reproducibility. You can change the cluster count and
random seed from the command line.

The default of five follows the final five-cluster fit and five-segment conclusion
in the supplied notebook. The notebook also contains an earlier four-cluster fit
and its repository description says four groups; those statements are
inconsistent. The production-oriented CLI makes the final choice explicit and
configurable rather than claiming that five is universally optimal.

### 4. Cluster profiling and visualization

The pipeline writes cluster counts and RFM mean/median summaries, a two-dimensional
PCA projection for visualization, and RFM boxplots. PCA is only a visualization
step; K-Means is fitted on the three standardized RFM features, not on the PCA
coordinates.

## Repository structure

```text
E-Retail-Customer-Segmentation-using-K-Means-Clustering/
├── .github/
│   └── workflows/
│       └── tests.yml
├── artifacts/                 # Generated outputs (not committed)
│   └── .gitkeep
├── data/
│   ├── .gitkeep
│   └── README.md
├── notebooks/
│   └── e-retail-customer-segmentation-k-means.ipynb
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Environment setup

Python 3.10 or newer is recommended.

### Windows (Command Prompt)

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the pipeline

1. Place the dataset at `data/Online Retail.xlsx` (or choose another path).
2. From the repository root, run:

```bash
python -m src.train --input "data/Online Retail.xlsx" --output-dir artifacts --n-clusters 5 --random-state 42 --verbose
```

Optional arguments:

| Argument | Default | Description |
|---|---:|---|
| `--input` | `data/Online Retail.xlsx` | Input `.xlsx`, `.xls` or `.csv` file |
| `--output-dir` | `artifacts` | Destination for generated files |
| `--n-clusters` | `5` | Number of K-Means clusters; must be at least 2 and less than customer count |
| `--random-state` | `42` | Reproducibility seed |
| `--verbose` | off | Enable informational logs |

Example with a different cluster count:

```bash
python -m src.train --input data/Online-Retail.csv --n-clusters 4
```

## Outputs and model artifacts

After a successful run, `artifacts/` contains:

| File | Description |
|---|---|
| `segmentation_pipeline.joblib` | Fitted scaler, fitted K-Means model and feature metadata |
| `customer_segments.csv` | Customer ID, RFM features and assigned cluster |
| `cluster_profiles.csv` | Cluster size plus mean and median RFM values |
| `metrics.json` | Customer count, cluster count, inertia and silhouette score |
| `customer_segments_pca.png` | Two-dimensional PCA visualization |
| `rfm_cluster_profiles.png` | RFM boxplots grouped by cluster |

These artifacts are generated by running the pipeline; they are not precomputed
results committed to the repository.

## Scoring new transactions

Train the model first. Then provide a new transaction extract with the same
required input schema:

```bash
python -m src.predict --input "data/new_transactions.xlsx" --model artifacts/segmentation_pipeline.joblib --output artifacts/scored_customers.csv
```

The scoring script builds RFM features for the supplied extract, applies the
**saved scaler** and assigns clusters using the **saved K-Means model**. Do not
retrain between scoring batches if cluster IDs need to remain comparable.

For reliable comparisons over time, use a fixed business reference date and a
consistent transaction lookback window. The simple CLI currently derives the
reference date from each input extract; adapt the scoring process to a fixed
reference date before using it for recurring production campaigns.

## Evaluation and interpretation

The pipeline reports:

- **Inertia (WCSS):** within-cluster sum of squared distances. It generally
  decreases as the number of clusters increases and should not be used alone to
  choose `k`.
- **Silhouette score:** a cohesion/separation measure computed on the standardized
  RFM space. Higher values indicate better-separated clusters, but business
  usefulness and segment stability must also be considered.

No new performance metric is claimed in this README because the notebook file
does not provide a complete reproducible execution record for the CLI pipeline.
Run the commands locally to generate metrics for the exact dataset and package
version you use.

## Original notebook findings

The supplied notebook documents the following five-cluster profile. These are
the notebook's reported values, not fresh results from the new CLI pipeline:

| Cluster | Mean recency (days) | Mean frequency | Mean monetary | Notebook interpretation |
|---:|---:|---:|---:|---|
| 0 | 250.28 | 1.80 | 454.58 | Inactive / at-risk |
| 1 | 14.85 | 19.65 | 7,095.06 | Loyal customers |
| 2 | 3.67 | 64.67 | 241,136.56 | Top customers |
| 3 | 6.18 | 88.36 | 54,540.58 | High-frequency, high-spender |
| 4 | 44.81 | 3.76 | 1,131.84 | Moderate spenders |

The original notebook also shows a four-cluster model fit before a later five-cluster
fit. It uses `StandardScaler`, an Elbow/WCSS loop, K-Means, pairplots, a
Recency-vs-Monetary scatterplot, PCA visualization and cluster mean profiling.

The original notebook should be treated as an exploratory analysis record. The
repeatable CLI pipeline is maintained separately under `src/`.

## Engineering practices and limitations

Included:

- input-schema checks and clear errors for missing or unsupported files;
- deterministic K-Means configuration (`random_state`, explicit `n_init`);
- reusable training and scoring entry points;
- saved preprocessing and model objects to keep scoring transformations aligned;
- generated CSV summaries, JSON metrics and diagnostic plots;
- unit tests and a GitHub Actions test workflow;
- `.gitignore` rules to keep local data and generated model artifacts out of Git.

Not included / still required before business deployment:

- no web service, dashboard, scheduled batch orchestration or cloud deployment;
- no automated drift monitoring, model registry, access control or audit logging;
- no validated business thresholds or campaign uplift experiment;
- no guarantee that cluster labels have the same meaning after retraining;
- no data licensing or privacy review for a particular deployment context.

This is a **reproducible, production-oriented analytics pipeline**, not a deployed
production service. Validate data quality, segment stability, business outcomes
and governance requirements before using the output for customer-facing decisions.

## Tests and CI

Run tests locally:

```bash
pytest -q
```

GitHub Actions runs the test suite on pushes and pull requests to `main`.

## Future improvements

- Compare candidate cluster counts using silhouette, Calinski-Harabasz,
  Davies-Bouldin, elbow analysis and business interpretability.
- Evaluate log transformation or robust scaling for skewed Frequency and
  Monetary distributions.
- Add fixed reference dates and rolling-window RFM snapshots for repeatable
  time-based scoring.
- Add data-drift and segment-stability monitoring.
- Add a documented batch schedule or API only when a deployment use case requires it.
- Validate marketing actions through controlled experiments rather than assuming
  clustering alone improves retention or revenue.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Author

**Rahul Sharma**  
GitHub: [@Rahul29999](https://github.com/Rahul29999)

