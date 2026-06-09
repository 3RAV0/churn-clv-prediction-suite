# Churn-CLV Prediction Suite

End-to-end customer analytics system combining churn prediction, customer lifetime value (CLV) estimation, and behavioral segmentation. Three independent modules unified into a single decision matrix that converts predictions into actionable business recommendations.

[![Python](https://img.shields.io/badge/python-3.10-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/status-active%20development-orange)]()

---

## Project Status

This is an actively developing project. Current progress:

- [x] **Phase 1:** Exploratory Data Analysis — Telco Customer Churn
- [x] **Phase 2:** Exploratory Data Analysis — Online Retail II
- [ ] **Phase 3:** Preprocessing and Feature Engineering
- [ ] **Phase 4:** Churn Prediction Modeling
- [ ] **Phase 5:** SHAP Explainability and Business Metrics
- [ ] **Phase 6:** Customer Lifetime Value (BG/NBD + Gamma-Gamma)
- [ ] **Phase 7:** Customer Segmentation
- [ ] **Phase 8:** Unified Decision Matrix
- [ ] **Phase 9:** Streamlit Dashboard
- [ ] **Phase 10:** Final Documentation and Deployment

The EDA phases are complete with comprehensive findings documents (1,256 total lines of analysis). The repository will be updated as each subsequent phase is delivered.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Methodology](#methodology)
- [Project Structure](#project-structure)
- [Setup and Reproduction](#setup-and-reproduction)
- [Detailed Documentation](#detailed-documentation)
- [Future Work](#future-work)

---

## Project Highlights

- **Three-module customer analytics suite** addressing complementary business questions: who is leaving, who is valuable, and how should customers be grouped
- **Industry-relevant datasets**: Telco Customer Churn (7,043 customers, 21 features) for classification and Online Retail II (1.07M transactions over 2 years) for transactional CLV
- **Comprehensive EDA**: 1,256 lines of methodological documentation across two datasets, identifying 7+ predictive signals in Telco and extreme Pareto distribution in Retail (top 5% generate 52% of revenue)
- **Business-oriented evaluation**: Cost-sensitive metrics, threshold tuning against business value, SHAP explainability for individual predictions
- **Unified decision matrix**: 4-quadrant action framework that translates model predictions into specific business recommendations

---

## Project Overview

In any subscription, telecom, or e-commerce business, three strategic questions dominate customer management:

1. **Who is about to leave?** — Churn prediction
2. **How much is each customer worth?** — Customer Lifetime Value
3. **How should we group customers for action?** — Behavioral segmentation

This project addresses all three with separate modeling approaches, then combines their outputs into a unified decision matrix. The result is a customer analytics product that converts predictions into dollar-quantified business actions.

### Business Value Framework

| Module | Output | Business Question Answered |
|---|---|---|
| **A. Churn Predictor** | 0-1 churn probability | "Who do I need to save?" |
| **B. CLV Estimator** | Predicted lifetime value | "Where should I invest retention budget?" |
| **C. Behavioral Segmenter** | Segment ID and profile | "What's my marketing strategy by segment?" |

### Unified Decision Matrix

The three modules combine into a 4-quadrant action framework:

| | Low CLV | High CLV |
|---|---|---|
| **High Churn Risk** | Let go (not cost-effective) | URGENT: VIP retention campaign |
| **Low Churn Risk** | Automated maintenance | Loyal gold: upsell, referral programs |

This matrix is the project's flagship deliverable — a concrete tool that non-technical stakeholders can use to make resource allocation decisions.

---

## Architecture

```
                    ┌─────────────────────────────┐
                    │   Telco Customer Churn      │
                    │   (7,043 customers, 21 cols)│
                    └─────────────┬───────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────────┐
                    │   Module A:                  │
                    │   Churn Prediction          │
                    │   (XGBoost + SHAP)           │
                    └─────────────┬───────────────┘
                                  │
                                  │  churn_probability
                                  │
                    ┌─────────────────────────────┐
                    │   Online Retail II           │
                    │   (1.07M transactions)       │
                    └─────────────┬───────────────┘
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
        ┌──────────────────┐          ┌──────────────────┐
        │   Module B:       │          │   Module C:       │
        │   CLV Estimator   │          │   Segmentation    │
        │   (BG/NBD)        │          │   (RFM + K-Means) │
        └────────┬──────────┘          └──────────┬───────┘
                 │                                │
                 │ clv_12m                        │ segment_id
                 │                                │
                 └──────────────┬─────────────────┘
                                ▼
                  ┌──────────────────────────┐
                  │   Decision Matrix        │
                  │   (4-quadrant strategy)  │
                  └──────────────────────────┘
```

---

## Datasets

### Dataset 1: Telco Customer Churn

**Source:** [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM-sourced)

| Metric | Value |
|---|---|
| Customers | 7,043 |
| Features | 21 (1 target + 20 predictors) |
| Churn rate | 26.54% |
| Data type | Snapshot (no temporal dimension) |

**Why this dataset:**
- Industry-standard benchmark for churn classification
- Moderate class imbalance (suitable for class weighting, not requiring SMOTE)
- Rich feature mix: demographics, services, contracts, billing
- Many published comparisons exist as performance reference

### Dataset 2: Online Retail II

**Source:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

| Metric | Value |
|---|---|
| Transactions | 1,067,371 |
| Date range | 2009-12-01 to 2011-12-09 (738 days) |
| Unique customers (after cleaning) | 5,881 |
| Usable transactions (after cleaning) | 805,620 |
| UK concentration | 91.94% |

**Why this dataset:**
- Real transactional data suitable for BG/NBD probabilistic CLV
- Two-year observation period enables meaningful recency analysis
- Mixed B2B/B2C customer base creates natural segmentation opportunity
- Industry-standard for CLV modeling examples

### Why Two Datasets

A single dataset cannot answer all three business questions. Telco has churn labels but no transaction history. Retail has transactions but no explicit churn indicator. Using both demonstrates the ability to work with multiple data sources and shows that churn and CLV are complementary, not redundant, tasks.

---

## Exploratory Data Analysis

### Telco: Churn Distribution Overview

The dataset shows a moderate class imbalance with 26.54% churn rate — not severe enough to require SMOTE, but significant enough that accuracy alone would be misleading.

![Churn Distribution](reports/figures/01_telco_churn_distribution.png)

**Implication:** A naive "no churn" classifier would achieve 73.5% accuracy without learning anything. The primary evaluation metric must be ROC-AUC, F1, or PR-AUC rather than raw accuracy.

### Telco: Demographic Patterns

Four demographic features show varying predictive strength for churn:

![Demographics by Churn](reports/figures/02_telco_demographics_churn.png)

**Key findings:**
- **Gender** has negligible effect (26.9% vs 26.2%) — model will not produce gender-biased predictions
- **Senior citizens** churn at 41.7% vs 23.6% for non-seniors (1.77× higher)
- **Customers without partners** churn at 33.0% vs 19.7% with partners
- **Customers without dependents** churn at 31.3% vs 15.5% with dependents

The pattern is consistent: stable life situations correlate with low churn. The combination of senior, single, no dependents creates a high-risk demographic profile.

### Telco: Service Features and Add-ons

Service feature analysis revealed a critical pattern in internet service and add-on services:

![Service Features](reports/figures/03_telco_services_churn.png)

**Critical findings:**
- **Fiber optic users churn at 41.9% vs 19.0% for DSL** — a 2.2× difference attributable to premium pricing creating high expectations
- **Add-on services (OnlineSecurity, TechSupport, OnlineBackup, DeviceProtection) all show similar 2.7-2.9× churn ratios** between absence and presence — indicating either causal stickiness or selection effect (or both)
- **Phone service has minimal predictive power** because 90% of customers have it

### Telco: Contract and Billing — The Strongest Signals

This visualization contains the single most important pattern in the entire Telco analysis:

![Contract and Billing](reports/figures/04_telco_contract_churn.png)

**The most extreme pattern in the dataset:**
- **Month-to-month contracts churn at 42.7%, two-year contracts at 2.8%** — a 15.3× difference
- **Electronic check payment shows 45.3% churn vs ~16% for automatic methods** — a 3× difference attributable to friction reduction in automatic payments
- **Paperless billing customers churn 2× more** — a counterintuitive finding explained by demographic proxying (digital natives shop alternatives more readily)

These three features alone explain the majority of churn variance and have clear actionable interpretations.

### Telco: Numeric Feature Distributions

The most actionable temporal pattern in the entire project:

![Numeric Distributions](reports/figures/05_telco_numeric_distributions.png)

**The first-six-months pattern:**
- Tenure distribution is bimodal with peaks at 0-5 months (new customers) and 65-72 months (long-term loyalists)
- Churn is heavily concentrated in the first six months — customers who survive year one are highly likely to remain
- This insight has immediate business application: customer success investment should concentrate on the early relationship period

**Multicollinearity warning:** TotalCharges has 0.83 correlation with tenure (TotalCharges ≈ MonthlyCharges × tenure). Linear models will need one of them dropped or feature-engineered.

### Telco: Correlation Matrix

Summary of relationships between numeric features and the target:

![Correlation Matrix](reports/figures/06_telco_correlation_matrix.png)

**Correlations with Churn:**
- Tenure: -0.352 (strongest single feature)
- MonthlyCharges: +0.193
- TotalCharges: -0.199 (proxy for tenure)
- SeniorCitizen: +0.151

### Retail: Temporal Pattern

The Retail dataset shows strong seasonality with B2B-driven Christmas pre-order behavior:

![Monthly Transaction Volume](reports/figures/06_retail_temporal_pattern.png)

**Three key temporal findings:**
- **November is the peak month** in both 2010 (78K transactions) and 2011 (85K transactions) — driven by B2B wholesalers stocking up for Christmas retail season
- **Year-over-year growth of 8.6%** between peaks indicates a healthy, growing business
- **December 2011 contains only 9 days of data** — the dataset cuts off at 2011-12-09, requiring a `reference_date = 2011-12-10` for recency calculations rather than today's date

### Retail: Geographic Concentration

This is a UK-centric online retailer with secondary international shipping markets:

![Country Distribution](reports/figures/07_retail_country_distribution.png)

**Distribution highlights:**
- United Kingdom: 91.94% of transactions
- Top European partners: Ireland (EIRE), Germany, France, Netherlands
- Top 5 countries combined: 97.5% of transactions
- Other 38 countries: less than 3% combined — candidates for "Other" consolidation in features

### Retail: Customer Spend Distribution

The customer spending distribution reveals extreme long-tail behavior requiring specialized handling:

![Customer Spend Distribution](reports/figures/08_retail_customer_spend_distribution.png)

**Key observations:**
- **Linear scale (left)** appears as a single tall bar — all customers compressed into the low end with a handful of mega-customers stretching the x-axis to £600K+
- **Log-log scale (right)** reveals the true distribution is approximately power-law (a straight line in log-log space)
- **Mean-to-median ratio is 3.4×** (£3,017 vs £898) — far exceeding the typical 1.5-2.0× ratio for retail
- Standard scaling will fail for clustering — log transformation is required

### Retail: Transaction Frequency Distribution

The frequency pattern validates BG/NBD as the right CLV model:

![Transaction Frequency](reports/figures/09_retail_transaction_frequency.png)

**Critical findings:**
- **27.6% of customers are single-purchase** (1,626 of 5,881) — these cannot be modeled by BG/NBD individually
- **72.4% are repeat customers** — strong engagement above sector average of 50-60%
- The exponential decay pattern (each transaction count tier ~30-40% smaller than the previous) matches BG/NBD's theoretical assumptions, validating the model choice
- **Average repeat customer makes 8.31 transactions** — substantial lifetime engagement

The single-purchase segment will need special handling: either excluded from BG/NBD modeling or treated as a separate "casual buyer" segment with a fixed value rather than a predicted one.

### Retail: Basket Size and B2B Indicators

Per-invoice basket analysis reveals the B2B presence in the customer base:

![Basket Size](reports/figures/10_retail_basket_size.png)

**Key observations:**
- **Median basket: 15 unique items** — typical B2C retail is 3-5 items
- **75th percentile: 27 unique items** — substantial wholesale activity
- **Maximum: 541 unique items in one basket** — confirmed B2B order
- **Single mega-transaction of £168,470** by one customer for 80,995 units of one product — either a massive B2B order or a data quality issue requiring careful handling

This B2B/B2C mix means clustering will likely produce distinct segments requiring different retention strategies — casual buyers respond to email promotions while B2B customers need account management.

---

## Methodology

### Phase 1-2: Exploratory Data Analysis (Complete)

Comprehensive data analysis across both datasets. Findings are documented in:
- [`reports/EDA_FINDINGS_TELCO.md`](reports/EDA_FINDINGS_TELCO.md) — 521 lines
- [`reports/EDA_FINDINGS_RETAIL.md`](reports/EDA_FINDINGS_RETAIL.md) — 735 lines

### Phase 3: Preprocessing (Planned)

**Telco preprocessing:**
- Convert TotalCharges from string to numeric (handle 11 NaN values from new customers)
- Encode binary categoricals (Yes/No → 1/0)
- One-hot encode multi-category features (Contract, PaymentMethod, etc.)
- Engineer derived features: `avg_monthly_charge`, `num_addons`, `is_new_customer`
- Stratified 80/20 train/test split on Churn

**Retail preprocessing:**
- Drop 243,007 transactions with NaN Customer ID
- Drop 19,494 cancellations and 3,457 anomalous negative-quantity rows (single filter: Quantity > 0)
- Drop 6,207 zero/negative price rows
- Compute TotalAmount = Quantity × Price
- Aggregate to customer-level RFM features with reference_date = 2011-12-10

**Reusable modules:** `TelcoPreprocessor`, `RetailPreprocessor`, `RFMCalculator` classes in `src/data/preprocessor.py`

### Phase 4: Churn Modeling (Planned)

**Baseline models:**
- Dummy classifier (sanity check)
- Logistic Regression (interpretable baseline)
- Random Forest, XGBoost, LightGBM, CatBoost (model family comparison)

**Class imbalance handling:**
- Compare class weighting, SMOTE, and threshold tuning
- Select winning approach via cost-sensitive evaluation

**Hyperparameter tuning:**
- Optuna with 50 trials on the best baseline model
- Optimize for ROC-AUC, then evaluate against business metrics

### Phase 5: Explainability and Business Metrics (Planned)

**SHAP analysis:**
- Global feature importance
- Per-customer prediction explanations
- Interaction effects via dependence plots

**Cost-sensitive evaluation:**
- Define cost structure: cost of losing customer vs cost of retention campaign
- Find threshold that maximizes net business value
- Generate threshold-value curves for stakeholder decision-making

### Phase 6: CLV Modeling (Planned)

**Probabilistic approach (BG/NBD + Gamma-Gamma):**
- Beta-Geometric Negative Binomial Distribution for transaction frequency
- Gamma-Gamma model for average transaction value
- 12-month CLV forecasts with confidence intervals

**Comparison approach (Supervised ML):**
- Frame CLV as regression: predict next 6 months of spending
- XGBoost/LightGBM regressors with RFM features
- Compare ML estimates against probabilistic estimates for cross-validation

### Phase 7: Segmentation (Planned)

**RFM-based rule segmentation:**
- Champions, Loyal Customers, Potential Loyalists, At-Risk, Lost, Hibernating
- Business-friendly labels for non-technical stakeholders

**K-Means clustering:**
- Optimal K via elbow method + silhouette analysis
- Log-transformed RFM features as inputs
- t-SNE 2D visualization for explainability

### Phase 8: Decision Matrix (Planned)

Combine churn probability, CLV, and segment ID into a unified customer view. Apply quadrant-based action assignment.

### Phase 9: Dashboard (Planned)

Streamlit application with three views:
- Customer lookup (per-customer prediction view with SHAP explanation)
- Portfolio overview (segment distribution, total CLV at risk)
- Action queue (sorted list of customers needing intervention)

---

## Project Structure

```
churn-clv-prediction-suite/
├── data/
│   ├── raw/                              # Original datasets (gitignored)
│   │   ├── telco_churn.csv
│   │   ├── online_retail_II.xlsx
│   │   └── online_retail_II_combined.parquet (regenerated locally)
│   └── processed/                        # Train/test sets (gitignored)
├── notebooks/
│   ├── 01_eda_telco.ipynb               # Telco exploratory analysis (complete)
│   ├── 02_eda_retail.ipynb              # Retail exploratory analysis (complete)
│   ├── 03_preprocessing_telco.ipynb     # Pending
│   ├── 04_preprocessing_retail.ipynb    # Pending
│   ├── 05_rfm_calculation.ipynb         # Pending
│   ├── 06_churn_baseline.ipynb          # Pending
│   ├── 07_imbalanced_handling.ipynb     # Pending
│   ├── 08_xgboost_tuning.ipynb          # Pending
│   ├── 09_shap_explainability.ipynb     # Pending
│   ├── 10_business_metrics.ipynb        # Pending
│   ├── 11_clv_probabilistic.ipynb       # Pending
│   ├── 12_clv_supervised.ipynb          # Pending
│   ├── 13_segmentation.ipynb            # Pending
│   └── 14_unified_decision_matrix.ipynb # Pending
├── src/
│   └── data/
│       └── preprocessor.py              # Reusable preprocessing classes
├── reports/
│   ├── EDA_FINDINGS_TELCO.md            # Comprehensive Telco analysis (complete)
│   ├── EDA_FINDINGS_RETAIL.md           # Comprehensive Retail analysis (complete)
│   ├── CHURN_FINDINGS.md                # Pending
│   ├── CLV_FINDINGS.md                  # Pending
│   ├── SEGMENTATION_FINDINGS.md         # Pending
│   └── figures/                         # All visualizations
├── models/                              # Trained models (gitignored)
├── dashboard/                           # Streamlit app (pending)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup and Reproduction

### Prerequisites
- Python 3.10+
- Linux/macOS (Windows requires WSL for some packages)
- ~5GB disk space for datasets and models

### Installation

```bash
# Clone repository
git clone https://github.com/3RAV0/churn-clv-prediction-suite.git
cd churn-clv-prediction-suite

# Create virtual environment
python3 -m venv venv_churn
source venv_churn/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Dataset Setup

**Telco Customer Churn:**
1. Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
2. Place CSV file at `data/raw/telco_churn.csv`

**Online Retail II:**
```bash
cd data/raw
wget https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
unzip "online+retail+ii.zip"
```

### Reproduction Order

The notebooks should be run in numerical order. Currently available:

1. **`01_eda_telco.ipynb`** — Telco exploratory analysis (~5-10 minutes)
2. **`02_eda_retail.ipynb`** — Retail exploratory analysis (~10-15 minutes; first run loads 1M rows from Excel)

Additional notebooks will be added as subsequent phases complete.

---

## Detailed Documentation

This project emphasizes thorough documentation alongside code. Each phase produces a comprehensive findings document:

| Document | Status | Length | Content |
|---|---|---|---|
| [EDA_FINDINGS_TELCO.md](reports/EDA_FINDINGS_TELCO.md) | Complete | 521 lines | Telco data analysis, predictor identification, preprocessing decisions |
| [EDA_FINDINGS_RETAIL.md](reports/EDA_FINDINGS_RETAIL.md) | Complete | 735 lines | Retail data analysis, customer behavior patterns, modeling decisions for CLV/segmentation |
| CHURN_FINDINGS.md | Pending | — | Churn modeling, SHAP analysis, business metrics |
| CLV_FINDINGS.md | Pending | — | BG/NBD methodology, validation, comparison to supervised approach |
| SEGMENTATION_FINDINGS.md | Pending | — | RFM-based and K-Means segmentation, profile characterization |

Each findings document includes a section of "Interview Talking Points" with concrete sentences usable for explaining the project verbally.

---

## Future Work

### Immediate Next Steps

The next phase is **preprocessing and feature engineering**, transforming raw data into modeling-ready features. This includes building the reusable `TelcoPreprocessor`, `RetailPreprocessor`, and `RFMCalculator` classes that will be used throughout the modeling phases.

### Project Completion Targets

Once all phases are complete, the deliverables will be:
- Six findings documents totaling ~3,500 lines of analysis
- 14 reproducible Jupyter notebooks
- Reusable preprocessing and modeling modules
- Trained models for churn (XGBoost), CLV (BG/NBD), and segmentation (K-Means)
- Streamlit dashboard with live predictions
- Comprehensive README with final results and visualizations

### Production-Readiness Considerations

For real deployment, the system would still need:
- Live data connection (currently uses static datasets)
- A/B testing framework against rule-based baselines
- Drift monitoring (customer behavior evolves)
- Retraining pipeline (monthly or quarterly)
- Latency SLA definition for the dashboard
- User authentication and access control

---

## License

MIT License — see [LICENSE](LICENSE) file for details.

---

## Contact

**Mehmet Bahçeci**

- GitHub: [@3RAV0](https://github.com/3RAV0)
- Email: bahceci.mehmet@outlook.com
- Project Link: [https://github.com/3RAV0/churn-clv-prediction-suite](https://github.com/3RAV0/churn-clv-prediction-suite)

---

## Acknowledgments

- **Datasets**: IBM (Telco Customer Churn via Kaggle) and UCI Machine Learning Repository (Online Retail II)
- **Methodology**: Bruce Hardie's BG/NBD work for probabilistic CLV modeling, plus the `lifetimes` Python package