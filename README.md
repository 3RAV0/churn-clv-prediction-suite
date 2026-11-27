# Churn-CLV Prediction Suite

End-to-end customer analytics system combining churn prediction, customer lifetime value (CLV) estimation, and behavioral segmentation. Three independent modules unified into a single decision matrix that converts predictions into actionable business recommendations.

[![Python](https://img.shields.io/badge/python-3.10-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/status-active%20development-orange)]()
[![Tableau](https://img.shields.io/badge/Tableau%20Public-Telco%20churn%20dashboard-1f77b4)](https://public.tableau.com/app/profile/mehmet.bah.eci/viz/TelcoCustomerChurnEDA/1Wherechurnis)

---

## Project Status

This is an actively developing project. Current progress:

- [x] **Phase 1:** Exploratory Data Analysis — Telco Customer Churn (redone from scratch with a tested, step-by-step method)
- [ ] **Phase 2:** Exploratory Data Analysis — Online Retail II (first pass done; being redone with the same method)
- [ ] **Phase 3:** Preprocessing and Feature Engineering
- [ ] **Phase 4:** Churn Prediction Modeling
- [ ] **Phase 5:** SHAP Explainability and Business Metrics
- [ ] **Phase 6:** Customer Lifetime Value (BG/NBD + Gamma-Gamma)
- [ ] **Phase 7:** Customer Segmentation
- [ ] **Phase 8:** Unified Decision Matrix
- [ ] **Phase 9:** Streamlit Dashboard
- [ ] **Phase 10:** Final Documentation and Deployment

The Telco analysis is complete: a 24-step notebook with 263 automated checks, 16 figures, a findings report and the data files for a Tableau dashboard. The Retail analysis is being redone to the same standard. The repository will be updated as each phase is delivered.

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
- **Evidence-first EDA**: every step of the Telco analysis ends in automated checks (263 in total), rates are reported with sample sizes and confidence intervals, and raw gaps are re-tested like for like — which overturned several conclusions of the first pass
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

### Telco: Findings at a Glance

Full report: [`reports/EDA_FINDINGS_TELCO.md`](reports/EDA_FINDINGS_TELCO.md). Notebook: [`notebooks/01_eda_telco.ipynb`](notebooks/01_eda_telco.ipynb).

The analysis never modifies the raw data, flags problems instead of dropping rows, and ends every step with checks that stop the notebook if they fail.

![Churn Distribution](reports/figures/telco_02_churn_distribution.svg)

**26.5 % of customers churned** (1,869 of 7,043). A model that never flags anyone is 73.5 % "accurate" and finds no churner, so accuracy is not a useful headline metric here.

### Telco: Where Churn Is

![Churn rate for combinations of two columns](reports/figures/telco_12_churn_rate_two_way.svg)

- **Contract and tenure are the two strongest predictors**, and they interact: tenure matters only for month-to-month customers (55 % churn in the first six months, 26 % after four years), while customers on one- and two-year contracts churn at a flat, low rate.
- **Fiber-optic customers on month-to-month contracts are 30 % of the base, 62 % of all churners and 72 % of the revenue lost to churn.**
- **Every additional add-on lowers churn**: fiber customers with none churn at 60 %, with all six at 9 %.

### Telco: What Each Column Says on Its Own

![Single-feature signal ranking](reports/figures/telco_08_single_feature_signal_ranking.svg)

All 19 predictors on one scale (cross-validated single-feature AUC; 0.50 means no signal). No single column gets beyond 0.74. `SeniorCitizen` ranks sixteenth despite a striking 41.7 % churn rate, because only 16 % of customers are seniors — a large gap in rates is not the same as a strong predictor. `gender` and `PhoneService` are indistinguishable from chance.

### Telco: Gaps That Do Not Survive a Like-for-Like Comparison

![Raw and adjusted odds ratios](reports/figures/telco_13_adjusted_odds_ratios.svg)

Each gap is measured twice: in the raw data, and comparing only customers with the same contract type and tenure band.

- **Fiber versus DSL holds** (odds ratio 3.1 raw, 3.4 adjusted).
- **The "partner" effect disappears** (2.0 → 1.0): customers with a partner simply have longer contracts and tenure.
- **The streaming effect reverses** (0.85 → 1.9).
- **"Expensive customers churn more" is a product-mix effect.** Across all customers price and churn rise together; inside each internet type the relationship reverses (Simpson's paradox).

### Telco: A Benchmark Before Any Model

![Rule-based risk score](reports/figures/telco_14_rule_based_risk_score.svg)

A four-condition points score — month-to-month contract, tenure under six months, electronic check, fiber — reaches an **AUC of 0.82 with no fitting at all**. Untuned reference models on all columns reach 0.85. Every model in this project is therefore reported as a gain over that score, not in isolation.

### Telco: The Revenue View

![Lost revenue by segment](reports/figures/telco_15_lost_revenue_by_segment.svg)

Churners are 26.5 % of customers but were paying 30.5 % of monthly revenue. Revenue is not profit — the dataset says nothing about costs — and it states no currency.

### Telco: Interactive Dashboard

**[Telco Customer Churn EDA on Tableau Public](https://public.tableau.com/app/profile/mehmet.bah.eci/viz/TelcoCustomerChurnEDA/1Wherechurnis)** — three dashboards:

1. **Where churn is** — contract by tenure, lost revenue by segment, churn along tenure
2. **What drives it** — predictor ranking, raw versus adjusted gaps, price within internet type, number of add-ons
3. **Who to act on** — the rule-based risk score and a first decision matrix (risk by value)

The risk score and decision matrix on the third dashboard are rule-based placeholders; they will be replaced by model-based values once the churn model is built.

The [`tableau/`](tableau/) folder holds the files behind the dashboard: a customer table (one row per customer, original columns plus tested presentation columns such as tenure bands, segment labels and the points score), a data dictionary, and three result tables with confidence intervals, predictor rankings and adjusted odds ratios.

> **Note on the Retail sections below.** They come from the first pass of the analysis and are being redone with the method used for Telco. Some figures will change — in particular customer spend, because the first pass counted orders that were later cancelled.

### Retail: Temporal Pattern

The Retail dataset shows strong seasonality with B2B-driven Christmas pre-order behavior:

![Monthly Transaction Volume](reports/figures/07_retail_temporal_pattern.svg)

**Three key temporal findings:**
- **November is the peak month** in both 2010 (78K transactions) and 2011 (85K transactions) — driven by B2B wholesalers stocking up for Christmas retail season
- **Year-over-year growth of 8.6%** between peaks indicates a healthy, growing business
- **December 2011 contains only 9 days of data** — the dataset cuts off at 2011-12-09, requiring a `reference_date = 2011-12-10` for recency calculations rather than today's date

### Retail: Geographic Concentration

This is a UK-centric online retailer with secondary international shipping markets:

![Country Distribution](reports/figures/08_retail_country_distribution.svg)

**Distribution highlights:**
- United Kingdom: 91.94% of transactions
- Top European partners: Ireland (EIRE), Germany, France, Netherlands
- Top 5 countries combined: 97.5% of transactions
- Other 38 countries: less than 3% combined — candidates for "Other" consolidation in features

### Retail: Customer Spend Distribution

The customer spending distribution reveals extreme long-tail behavior requiring specialized handling:

![Customer Spend Distribution](reports/figures/09_retail_customer_spend_distribution.svg)

**Key observations:**
- **Linear scale (left)** appears as a single tall bar — all customers compressed into the low end with a handful of mega-customers stretching the x-axis to £600K+
- **Log-log scale (right)** reveals the true distribution is approximately power-law (a straight line in log-log space)
- **Mean-to-median ratio is 3.4×** (£3,017 vs £898) — far exceeding the typical 1.5-2.0× ratio for retail
- Standard scaling will fail for clustering — log transformation is required

### Retail: Transaction Frequency Distribution

The frequency pattern validates BG/NBD as the right CLV model:

![Transaction Frequency](reports/figures/10_retail_transaction_frequency.svg)

**Critical findings:**
- **27.6% of customers are single-purchase** (1,626 of 5,881) — these cannot be modeled by BG/NBD individually
- **72.4% are repeat customers** — strong engagement above sector average of 50-60%
- The exponential decay pattern (each transaction count tier ~30-40% smaller than the previous) matches BG/NBD's theoretical assumptions, validating the model choice
- **Average repeat customer makes 8.31 transactions** — substantial lifetime engagement

The single-purchase segment will need special handling: either excluded from BG/NBD modeling or treated as a separate "casual buyer" segment with a fixed value rather than a predicted one.

### Retail: Basket Size and B2B Indicators

Per-invoice basket analysis reveals the B2B presence in the customer base:

![Basket Size](reports/figures/11_retail_basket_size.svg)

**Key observations:**
- **Median basket: 15 unique items** — typical B2C retail is 3-5 items
- **75th percentile: 27 unique items** — substantial wholesale activity
- **Maximum: 541 unique items in one basket** — confirmed B2B order
- **Single mega-transaction of £168,470** by one customer for 80,995 units of one product — either a massive B2B order or a data quality issue requiring careful handling

This B2B/B2C mix means clustering will likely produce distinct segments requiring different retention strategies — casual buyers respond to email promotions while B2B customers need account management.

---

## Methodology

### Phase 1: Telco EDA (Complete)

A 24-step notebook covering data quality, single columns, relationships with churn, relationships between columns, and the business view. Findings and the decisions they led to are in [`reports/EDA_FINDINGS_TELCO.md`](reports/EDA_FINDINGS_TELCO.md).

### Phase 2: Retail EDA (Being Redone)

First-pass findings are in [`reports/EDA_FINDINGS_RETAIL.md`](reports/EDA_FINDINGS_RETAIL.md). The analysis is being repeated with the same step-by-step, tested method.

### Phase 3: Preprocessing (Planned)

**Telco preprocessing** (working plan from the EDA; each point is confirmed by experiment during modelling):
- Convert `TotalCharges` to numeric; leave the 11 not-yet-billed customers (tenure 0) out of model training and evaluation
- Encode every yes/no column as 0/1; recode `No internet service` and `No phone service` to `No`
- One-hot encode multi-category columns (Contract, PaymentMethod, InternetService)
- Drop `gender` (no signal, and not reconstructible from other columns); audit model outputs by group for the remaining personal attributes
- For linear models: add `log_tenure`, drop `TotalCharges` and `MonthlyCharges` (both are restatements of other columns). For tree models: keep the original columns
- Cross-validation with customers of identical profile kept on the same side of each split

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
│   ├── 01_eda_telco.ipynb               # Telco exploratory analysis (complete, 263 checks)
│   ├── 02_eda_retail.ipynb              # Retail exploratory analysis (being redone)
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
│   ├── EDA_FINDINGS_RETAIL.md           # Retail analysis (first pass; being redone)
│   ├── CHURN_FINDINGS.md                # Pending
│   ├── CLV_FINDINGS.md                  # Pending
│   ├── SEGMENTATION_FINDINGS.md         # Pending
│   └── figures/                         # All visualizations
├── models/                              # Trained models (gitignored)
├── tableau/                             # Data files for the Telco Tableau dashboard
├── dashboard/                           # Streamlit app (pending)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup and Reproduction

### Prerequisites
- Python 3.10 to 3.12 (3.11 recommended; the pinned package versions have no builds for newer versions)
- Windows, Linux or macOS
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

| Document | Status | Content |
|---|---|---|
| [EDA_FINDINGS_TELCO.md](reports/EDA_FINDINGS_TELCO.md) | Complete | Data quality, predictors ranked on a common scale, interactions, adjusted comparisons, a rule-based benchmark, revenue view, fairness checks, decisions |
| [EDA_FINDINGS_RETAIL.md](reports/EDA_FINDINGS_RETAIL.md) | First pass; being redone | Retail data analysis, customer behavior patterns, modeling decisions for CLV/segmentation |
| CHURN_FINDINGS.md | Pending | Churn modeling, SHAP analysis, business metrics |
| CLV_FINDINGS.md | Pending | BG/NBD methodology, validation, comparison to supervised approach |
| SEGMENTATION_FINDINGS.md | Pending | RFM-based and K-Means segmentation, profile characterization |

Each findings document states how its numbers were verified, what is settled and what is still a working plan, and the limits of what the data can support.

---

## Future Work

### Immediate Next Steps

The next step is **redoing the Retail EDA** with the method used for Telco, followed by **preprocessing and feature engineering**: building the reusable `TelcoPreprocessor`, `RetailPreprocessor`, and `RFMCalculator` classes according to the decisions recorded in the two findings reports.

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