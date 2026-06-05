# E-Commerce Customer Behavior Analysis

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen)]()

A complete, end-to-end customer behavior analysis on the **UCI Online Retail II** dataset (2009–2011), covering the full analytics pipeline: data cleaning → exploratory analysis → RFM segmentation → statistical hypothesis testing → machine learning prediction → cohort retention analysis.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Analysis Pipeline](#analysis-pipeline)
  - [Phase 1: Data Cleaning](#phase-1-data-cleaning)
  - [Phase 2: Exploratory Data Analysis](#phase-2-exploratory-data-analysis)
  - [Phase 3: RFM Customer Segmentation](#phase-3-rfm-customer-segmentation)
  - [Phase 4: Statistical Hypothesis Testing](#phase-4-statistical-hypothesis-testing)
  - [Phase 5: Visual Report & Dashboard](#phase-5-visual-report--dashboard)
  - [Phase 6: ML Prediction — Customer Tier Classification](#phase-6-ml-prediction--customer-tier-classification)
  - [Phase 7: Cohort Retention Analysis](#phase-7-cohort-retention-analysis)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [How to Run](#how-to-run)
- [Output Gallery](#output-gallery)
- [Author](#author)

---

## Project Overview

**Question**: For a two-year-old UK-based e-commerce platform, who are the customers? Which ones drive the most value? Do purchasing behaviors differ across countries? Can we predict a customer's future value tier from their early behavior?

**Answer**: This project answers all of these questions through a 7-phase analysis pipeline — from raw transaction logs to actionable business recommendations, statistical tests, and machine learning models.

> This project is designed as a portfolio piece demonstrating the full analytics workflow expected in a data analyst / data scientist role.

---

## Dataset

| Property       | Value                         |
|----------------|-------------------------------|
| Source         | UCI Machine Learning Repository — Online Retail II |
| Timespan       | 2009-12-01 ~ 2011-12-09 (24 months) |
| Raw rows       | 1,067,371                     |
| Clean rows     | 762,556                       |
| Customers      | 5,720                         |
| Countries      | 43                            |
| Total Revenue  | GBP 10.0M                     |

**Note**: The raw dataset is **not** included in this repository (~90 MB, exceeds GitHub limits). Download it from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place it under `data/online_retail_II.csv` before running the pipeline.

---

## Analysis Pipeline

### Phase 1: Data Cleaning
**Script**: [`scripts/01_load_and_clean.py`](scripts/01_load_and_clean.py)

- Remove 243,007 rows with missing `Customer ID` (23% of raw data)
- Separate 19,494 cancellation/return transactions (Invoice prefix `C`)
- Remove rows with `Quantity ≤ 0` or `Price ≤ 0`
- Remove top 99.9th percentile outliers in transaction amount
- Create `TotalAmount = Quantity × Price`
- **Output**: `outputs/cleaned_data.csv` (762,556 clean rows)

### Phase 2: Exploratory Data Analysis
**Script**: [`scripts/02_eda.py`](scripts/02_eda.py)

- **Overall**: 5,720 customers · 34,111 invoices · GBP 10.0M revenue · mean order value GBP 293, median GBP 230
- **Time**: Monthly sales trends with annotated peak; weekday vs. weekend patterns (weekday avg 5,896 orders/day vs. weekend 2,314)
- **Geography**: UK dominates with 86.3% of revenue; Top 5 non-UK: Germany, EIRE, France, Belgium, Switzerland
- **Products**: Top 20 products revenue concentration analysis; long-tail distribution confirmed
- **Customers**: CLV distribution (heavily right-skewed); 28% one-time buyers; Top 5% contribute ~36% of revenue (Pareto effect)
- **Outputs**: 5 charts — `monthly_trend.png`, `day_of_week.png`, `country_sales.png`, `top_products.png`, `customer_behavior.png`

### Phase 3: RFM Customer Segmentation
**Script**: [`scripts/03_rfm_segmentation.py`](scripts/03_rfm_segmentation.py)

- **Methodology**: Industry-standard RFM framework
  - **R** (Recency): days since last purchase (lower is better)
  - **F** (Frequency): number of unique invoices (higher is better)
  - **M** (Monetary): total spend in GBP (higher is better)
- **Scoring**: Quintile-based `safe_qcut` for each dimension (1–5 scale), handling duplicate boundary values
- **Segments** (4 tiers):

| Tier       | RFM Score | % of Customers | % of Revenue |
|------------|-----------|:--------------:|:------------:|
| VIP        | 12–15     | ~29%           | ~75%         |
| Potential  | 9–11      | ~26%           | ~18%         |
| Average    | 6–8       | ~26%           | ~6%          |
| At-Risk    | 3–5       | ~19%           | ~1%          |

- **Outputs**: `rfm_segmentation.png`, `rfm_scatter.png`, `outputs/rfm_segments.csv`

### Phase 4: Statistical Hypothesis Testing
**Script**: [`scripts/04_statistical_tests.py`](scripts/04_statistical_tests.py)

Three formal hypothesis tests, bridging textbook statistics to real-world data:

| Test | Question | Result |
|------|----------|--------|
| **Kruskal-Wallis H** | Do countries differ in per-item spend? | **H = 1,033, p < 0.001** — significant |
| **Pairwise Mann-Whitney U** (Bonferroni-corrected) | *Which* countries differ? | 7 of 10 country pairs significant |
| **Chi-Square Independence** | Is purchase time-period associated with customer tier? | **χ² = 503, p < 0.001** — significant |
| **Mann-Whitney U** | Do repeat buyers spend more on their first purchase? | **p = 0.66** — not significant |

> Statistical note: All tests are non-parametric (no normality assumed). Post-hoc pairwise comparisons use Bonferroni correction to control family-wise error rate.

### Phase 5: Visual Report & Dashboard
**Script**: [`scripts/05_visual_report.py`](scripts/05_visual_report.py)

- **Comprehensive dashboard** (`final_dashboard.png`): 6-panel figure combining monthly trends, RFM pie, top countries, CLV distribution, R vs. F scatter, and an executive summary
- **One-page executive summary** (`executive_summary.png`): Designed to be visually scannable — key metrics, findings, and recommendations in a single image
- Terminal-printed final report with all key numbers dynamically computed from data

### Phase 6: ML Prediction — Customer Tier Classification
**Script**: [`scripts/06_predict_repeat.py`](scripts/06_predict_repeat.py)

Predict a customer's **final RFM tier** (4-class: VIP / Potential / Average / At-Risk) using only their first 3 months of behavior.

**Feature Engineering** (the "expand → filter → refine" workflow):
1. **Expand**: Engineer 55 features across 7 categories:
   - Basic transactions (16): orders, spend, items, basket size, price stats
   - Time patterns (6): time-of-day ratios, weekend ratio, hour variability
   - Monthly rhythm (10): per-month orders/spend, growth rates, active months
   - Order gaps (3): mean/std/max days between orders
   - Invoice stats (7): per-invoice spend/item variation, first-vs-last comparison
   - Product diversity (4): top-product hit rate, return rate, concentration, category spread
   - Country benchmark (1): spend vs. country average

2. **Filter**: Dual-path selection — features must survive **both**:
   - Random Forest importance (cumulative 90% threshold)
   - Logistic Regression coefficient magnitude (top 70%)
   - Intersection → manual deduplication of 4 redundant pairs

3. **Refine**: **55 → 24 features** with near-zero performance loss

**Models** (both with `GridSearchCV` tuning):

| Model | Accuracy | Baseline | Gain | VIP F1 |
|-------|:--------:|:--------:|:----:|:------:|
| Logistic Regression (One-vs-Rest) | 50.1% | 29.0% | +21pp | 0.64 |
| Random Forest (`class_weight='balanced'`) | 49.8% | 29.0% | +21pp | 0.62 |

**Top predictive features**: `EarlyTotalSpend`, `EarlySpendVsCountry`, `EarlyDaysActive`, `FirstMonth`

**Outputs**: `roc_curve.png`, `confusion_matrix.png`, `feature_importance.png`, `prediction_report.png`

### Phase 7: Cohort Retention Analysis
**Script**: [`scripts/07_cohort_retention.py`](scripts/07_cohort_retention.py)

- **Method**: Group customers by first-purchase month (cohort), track month-over-month retention
- **Key insight**: M0 → M1 sees the steepest drop (~80% churn after the first month)
- **Outputs**: `cohort_heatmap.png` (retention matrix), `cohort_curves.png` (retention curves per cohort), `cohort_summary.png` (stage-wise decay)

---

## Key Findings

1. **Pareto Effect Confirmed** — VIP customers (~29% of users) generate ~75% of total revenue. Top 5% alone contribute ~36%. Customer value is heavily concentrated.

2. **One-Time Buyer Problem** — ~28% of customers buy only once. Their median lifetime value is GBP 209 vs. GBP 1,100+ for repeat buyers (5× gap). Converting just 10% of them could add ~GBP 180K.

3. **Country-Level Differences Are Real** — Per-item spending varies significantly across countries (Kruskal-Wallis p < 0.001). Switzerland and Germany spend significantly more per item than average.

4. **First Purchase Amount ≠ Future Loyalty** — Repeat buyers and one-time buyers spend nearly identical amounts on their first purchase (Mann-Whitney U, p = 0.66). Behavioral signals (frequency density, time patterns, product diversity) are far more predictive than raw spend alone.

5. **Customer Tier Is Predictable from Early Behavior** — Using only the first 3 months of data, a Random Forest model predicts final RFM tier at 50.1% accuracy (baseline 29.0%), with VIP F1-score of 0.64.

---

## Project Structure

```
ecommerce-analysis/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/                          # Raw dataset (not tracked by git)
│   └── online_retail_II.csv
│
├── scripts/
│   ├── 01_load_and_clean.py       # Data cleaning pipeline
│   ├── 02_eda.py                  # Exploratory data analysis
│   ├── 03_rfm_segmentation.py     # RFM customer segmentation
│   ├── 04_statistical_tests.py    # Hypothesis testing (KW, Chi², M-W U)
│   ├── 05_visual_report.py       # Dashboard & executive summary
│   ├── 06_predict_repeat.py      # ML: RFM tier classification
│   └── 07_cohort_retention.py    # Cohort retention analysis
│
└── outputs/
    ├── cleaned_data.csv            # Intermediate output (Phase 1)
    ├── returns_data.csv            # Separated returns (Phase 1)
    ├── rfm_segments.csv            # RFM labels per customer (Phase 3)
    └── figures/                    # 16 PNG charts, 150–200 DPI
        ├── monthly_trend.png
        ├── day_of_week.png
        ├── country_sales.png
        ├── top_products.png
        ├── customer_behavior.png
        ├── rfm_segmentation.png
        ├── rfm_scatter.png
        ├── final_dashboard.png
        ├── executive_summary.png
        ├── roc_curve.png
        ├── confusion_matrix.png
        ├── feature_importance.png
        ├── prediction_report.png
        ├── cohort_heatmap.png
        ├── cohort_curves.png
        └── cohort_summary.png
```

> **Note**: Intermediate CSVs in `outputs/` are gitignored — they can be regenerated by running the pipeline.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.9+** | Core language |
| **pandas** | Data manipulation & aggregation |
| **numpy** | Numerical computation |
| **matplotlib** | Visualization (all charts) |
| **scipy** | Statistical tests (Kruskal-Wallis, Chi-square, Mann-Whitney U) |
| **scikit-learn** | ML modeling (Logistic Regression, Random Forest, GridSearchCV) |

---

## How to Run

### 1. Setup

```bash
git clone https://github.com/YYukino-0814/ecommerce-analysis.git
cd ecommerce-analysis
pip install -r requirements.txt
```

### 2. Download the dataset

Download `online_retail_II.csv` from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place it in the `data/` folder.

### 3. Run the full pipeline

```bash
# Run all 7 phases in order:
python scripts/01_load_and_clean.py
python scripts/02_eda.py
python scripts/03_rfm_segmentation.py
python scripts/04_statistical_tests.py
python scripts/05_visual_report.py
python scripts/06_predict_repeat.py
python scripts/07_cohort_retention.py
```

All output charts will be saved to `outputs/figures/`. Each script prints its findings to the terminal.

### 4. Expected runtime

| Phase | Approx. Time |
|-------|:------------:|
| 01–05 | < 30 seconds  |
| 06 (ML) | ~2–3 minutes (GridSearchCV on two models) |
| 07 | < 10 seconds |
| **Total** | **~3–4 minutes** |

---

## Output Gallery

### Final Dashboard
![Dashboard](outputs/figures/final_dashboard.png)

### RFM Segmentation
![RFM](outputs/figures/rfm_segmentation.png)

### Cohort Retention Heatmap
![Cohort](outputs/figures/cohort_heatmap.png)

### Feature Importance (ML)
![Feature Importance](outputs/figures/feature_importance.png)

*All 16 charts are in `outputs/figures/`.*

---

## Author

**YYukino-0814**

---

*Built as a portfolio project — Summer 2026*
