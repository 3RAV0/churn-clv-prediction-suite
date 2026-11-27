# Telco Customer Churn — EDA Findings

**Project:** Churn-CLV Prediction Suite
**Notebook:** [`notebooks/01_eda_telco.ipynb`](../notebooks/01_eda_telco.ipynb)
**Dataset:** IBM Telco Customer Churn — 7,043 customers, 21 columns, one row per customer
**Verification:** 263 automated checks in the notebook, all passing; every number below comes from a notebook output

---

## 1. Summary

- **The data is clean.** One real issue: 11 customers have a blank `TotalCharges`. They are exactly the 11 customers with zero tenure — new customers not yet billed.
- **26.5 % of customers churned** (1,869 of 7,043). A model that never flags anyone is 73.5 % "accurate", so accuracy is not a useful headline metric.
- **Contract and tenure dominate.** Each alone ranks churners above stayers about three times out of four (AUC 0.74). No single column does better.
- **Churn is concentrated.** Fiber-optic customers on month-to-month contracts are 30 % of the customer base, 62 % of all churners and 72 % of the revenue lost to churn.
- **Tenure matters only without a contract.** Among month-to-month customers churn falls from 55 % to 26 % as tenure grows; among customers on one- and two-year contracts it is flat and low.
- **"Expensive customers churn more" is a product-mix effect.** Across all customers price and churn rise together; inside each internet type the relationship reverses.
- **Several well-known gaps do not survive a like-for-like comparison.** The "partner" effect disappears once contract and tenure are held fixed; the streaming effect reverses.
- **A four-condition points score reaches AUC 0.82 with no fitting.** Untuned reference models reach 0.85. That is the realistic size of what machine learning adds here.

---

## 2. How the analysis was done

The notebook follows a fixed discipline, because the first version of this EDA drew several conclusions that turned out not to hold (section 14).

1. **The raw data is never modified.** It is loaded as text with no type inference, fingerprinted, and compared against that fingerprint at the end.
2. **Nothing is dropped during the EDA.** Rows with a problem are flagged in a separate table; what to do with them is a recorded decision, taken afterwards.
3. **Every step ends with checks.** Each check is a named assertion on the data (totals add up, flags are consistent, files read back equal to what was written). A failing check stops the notebook.
4. **Rates come with their sample size and a 95 % confidence interval**, and strength of association is reported as an effect size, not a p-value. With 7,043 rows almost every difference is "significant".
5. **Anything scored against the target is cross-validated**, so that no number is flattered by being evaluated on the data it was computed from.

The analysis has 24 steps (T0–T23) in five parts: data quality, single columns, relationships with churn, relationships between columns, and the business view.

---

## 3. Data quality

| Check | Result |
|---|---|
| Shape | 7,043 rows, 21 columns; column names as documented |
| Types | 20 of 21 columns conform fully to their expected type |
| Missing values, in seven different forms | Only 11 whitespace-only cells, all in `TotalCharges` |
| Identifier | 7,043 distinct IDs, one format, unrelated to churn |
| Repeated rows | None |
| Category values | 17 columns, 45 levels, all exactly as expected; smallest level is 9.7 % of customers |
| Consistency between columns | 12 rules tested, none violated by any row |
| Outliers (1.5 x IQR) | None in any numeric column |

**The 11 blank `TotalCharges`.** All 11 have `tenure = 0`, none has churned, and `tenure = 0` occurs nowhere else. The 613 customers with `tenure = 1` all have `TotalCharges` equal to `MonthlyCharges`. So `TotalCharges` means "billed so far", and for a customer who has just joined that is genuinely zero. The gap is structural, not random.

**Customers who are indistinguishable.** 42 customers (20 groups) are identical in every column except the ID. All of them are first-month customers on month-to-month contracts, most on the cheapest phone-only plan — exactly where different customers are expected to look alike. Not one identical pair exists beyond the first month, which is what accidental double entry would produce. They are flagged and kept. In 18 groups of customers with identical predictors, some churned and some stayed: no model can separate those.

**Columns that restate other columns.**

- `No internet service` in the six add-on columns is exactly the 1,526 customers with `InternetService = No`; `No phone service` is exactly the 682 with `PhoneService = No`.
- `TotalCharges` correlates 0.9996 with `MonthlyCharges x tenure`. The small difference is symmetric around zero and shrinks with tenure: the monthly charge is the current price, the total is what was actually billed.
- `MonthlyCharges` is reproduced from the service columns with R² = 0.9988. The implied price list is round: phone 20, multiple lines +5, DSL 25, fiber 50, four add-ons +5 each, two streaming services +10 each.

![Recorded total charges against monthly charge times tenure](figures/telco_01_total_vs_expected_charges.svg)

---

## 4. The target

![Churn distribution](figures/telco_02_churn_distribution.svg)

- 1,869 churned (26.54 %, 95 % interval 25.5–27.6 %); 5,174 stayed.
- Baselines any model must beat: accuracy 73.5 % with zero recall ("always stays"); F1 41.9 % ("always churns"); ROC-AUC 0.50; PR-AUC 0.265.
- A stratified 20 % test set holds about 374 churners, so a single split is noisy. Cross-validation is needed.
- The dataset is one snapshot. It records whether a customer churned, not when. Every churn rate here is a share of the customers in the snapshot, not a monthly or annual rate.

---

## 5. What each column says on its own

### Numeric columns

![Distributions of the numeric columns](figures/telco_03_numeric_distributions.svg)

- **`tenure`** piles up at both ends: 8.7 % of customers are in their first month and 5.1 % sit at exactly 72 months, the recording ceiling.
- **`MonthlyCharges`** has two humps — a tight cluster around 20 (phone only) and a broad one at 70–100 (internet). Its average describes neither group.
- **`TotalCharges`** is right-skewed, as it must be given `tenure`.

### Churn by category

![Churn rate by category level](figures/telco_05_churn_rate_by_category.svg)

| Column | Highest | Lowest |
|---|---|---|
| Contract | Month-to-month 42.7 % | Two year 2.8 % |
| Payment method | Electronic check 45.3 % | Credit card (automatic) 15.2 % |
| Internet service | Fiber optic 41.9 % | No internet 7.4 % |
| Online security | Without 41.8 % | With 14.6 % |
| Tech support | Without 41.6 % | With 15.2 % |
| Senior citizen | Yes 41.7 % | No 23.6 % |
| Gender | Female 26.9 % | Male 26.2 % |

Two things are easy to misread here:

- **Payment method is not "manual versus automatic".** Mailed check is also a manual method and churns at 19.1 %, next to the automatic methods. The gap is specific to electronic check.
- **Add-on columns borrow signal from internet type.** Their `No internet service` level (7.4 % churn) is the no-internet group again. Among customers who have internet, streaming TV makes a 3-point difference; online security and tech support make a 27-point difference.

### Churn along tenure and price

![Churn rate by tenure and by monthly charge](figures/telco_07_churn_rate_by_tenure_and_charges.svg)

- **62 % of the customers recorded in their first month churned** (380 of 613). One in five of all churners left in month one; 55.5 % within the first year. Among customers with more than five years, 6.6 %.
- **Churn does not rise steadily with price.** It runs 10 % → 28–32 % → 20 % → 36–40 % → 14 % across the price range. A correlation coefficient of 0.19 hides this shape entirely. Section 6 explains it.

### Ranking

![Single-feature signal ranking](figures/telco_08_single_feature_signal_ranking.svg)

All 19 predictors on one scale: how well each one alone ranks churners above stayers (cross-validated AUC; 0.50 is no signal).

| Rank | Predictor | AUC |
|---|---|---|
| 1–2 | Contract, tenure | 0.74 |
| 3–4 | Online security, tech support | 0.70 |
| 5 | Internet service | 0.70 |
| 7 | Payment method | 0.67 |
| 9–10 | Total charges, monthly charges | 0.65 |
| 16 | Senior citizen | 0.56 |
| 18–19 | Gender, phone service | 0.50 |

`SeniorCitizen` ranks sixteenth despite its 41.7 % churn rate, because only 16 % of customers are seniors: the column says nothing about the other 84 %. A large gap in rates is not the same as a strong predictor.

---

## 6. What overlaps with what

- **`TotalCharges` is the redundant numeric column.** With all three numeric columns in a linear model its variance inflation factor is 9.5; without it, the remaining pair has 1.06. `tenure` and `MonthlyCharges` are nearly independent (correlation 0.25).
- **The add-ons are not interchangeable.** Across all customers every pair of add-ons looks strongly related (Cramér's V 0.71–0.77), but that comes from the shared no-internet level. Among internet customers: streaming TV with streaming movies 0.44, online security with tech support 0.27, online security with streaming 0.04.
- **Risk markers travel together.** 77 % of fiber customers use paperless billing, 52 % of them pay by electronic check, and 73 % of senior citizens are on fiber. Their separate churn gaps cannot be added up.

![Associations between categorical columns](figures/telco_10_categorical_associations.svg)

### The price effect reverses inside each product

`InternetService` explains 82 % of the variance of `MonthlyCharges`. Splitting customers of each internet type into thirds by their own price:

| Internet type | Cheapest third | Middle third | Most expensive third |
|---|---|---|---|
| No internet | 9.1 % | 8.4 % | 4.6 % |
| DSL | 31.7 % | 18.0 % | 7.1 % |
| Fiber optic | 53.3 % | 42.4 % | 29.8 % |

Across all customers a higher price goes with more churn (+0.19); within each type it goes with less (−0.09, −0.27, −0.23). This is Simpson's paradox. Inside a product, a higher bill means more add-ons and a much longer tenure: the customers paying most are the most embedded. "Expensive customers churn more" only means that fiber customers churn more and fiber costs more.

---

## 7. Interactions, and where the churn is

![Churn rate for combinations of two columns](figures/telco_12_churn_rate_two_way.svg)

| | 0–6 months | 7–12 | 13–24 | 25–48 | 49–72 |
|---|---|---|---|---|---|
| Month-to-month | 55.2 % | 42.0 % | 37.7 % | 32.9 % | 26.0 % |
| One year | 10.3 % | 10.6 % | 8.1 % | 10.6 % | 12.9 % |
| Two year | (29 customers) | 0.0 % | 0.0 % | 2.2 % | 3.3 % |

- **Tenure matters only for month-to-month customers.** The reverse is not true: contract type matters at every tenure. A month-to-month customer of four years or more still churns at the overall average rate, against 3.3 % for a two-year customer of the same standing.
- **Every additional add-on lowers churn**, for both internet types: fiber from 60.4 % with none to 9.2 % with all six.
- **Electronic check carries extra churn under every contract type** (+21, +9 and +5 points).

| Segment | Share of customers | Share of all churners |
|---|---|---|
| Month-to-month (all) | 55.0 % | 88.6 % |
| Fiber optic + month-to-month | 30.2 % | 62.2 % |
| Two year (all) | 24.1 % | 2.6 % |

---

## 8. Which gaps survive a like-for-like comparison

Contract and tenure are related to almost everything else, so a group can show high churn simply because it contains many new, month-to-month customers. Each gap below is measured twice, as an odds ratio: in the raw data, and comparing only customers with the same contract type and tenure band (Mantel–Haenszel, 15 strata). The last column also holds internet type fixed.

![Raw and adjusted odds ratios](figures/telco_13_adjusted_odds_ratios.svg)

| Comparison | Raw | Same contract and tenure | + same internet type |
|---|---|---|---|
| Fiber optic vs DSL | 3.08 | 3.35 | – |
| Electronic check vs other methods | 4.02 | 2.47 | 1.64 |
| No online security vs has it | 4.19 | 2.01 | 1.64 |
| Paperless billing: yes vs no | 2.59 | 2.37 | 1.57 |
| Senior citizen: yes vs no | 2.31 | 2.12 | 1.47 |
| **No partner vs partner** | 2.01 | **0.98** | 1.02 |
| **Streaming TV: yes vs no** | **0.85** | **1.92** | 1.58 |
| Female vs male | 1.04 | 1.04 | 1.02 |

- **Fiber versus DSL is untouched** by contract and tenure.
- **Electronic check and missing online security** lose about half of their apparent effect and remain real.
- **Paperless billing and senior citizens** shrink mainly when internet type is held fixed: much of their raw gap is fiber showing through.
- **Partner disappears.** Customers with a partner churn less because they have longer contracts and longer tenure.
- **Streaming reverses.** In the raw data streaming customers churn slightly less; at equal contract and tenure they churn clearly more.

None of this is causal. Holding two or three columns fixed is not holding everything fixed, and no comparison here shows what would happen if a customer were moved from one group to the other.

---

## 9. Risk profiles and a benchmark

- A customer meeting all seven high-risk conditions named in the earlier report churns at 85 % — but there are 60 such customers, 0.9 % of the base. The first three conditions (month-to-month, fiber, tenure under six months) already give 74.8 % on 575 customers.
- A two-year contract alone gives 2.8 % churn on 1,695 customers.

![Rule-based risk score](figures/telco_14_rule_based_risk_score.svg)

**A points score as benchmark.** Three points for a month-to-month contract, two for tenure under six months, two for paying by electronic check, one for fiber. With no fitting at all it reaches an **AUC of 0.817**. Flagging everyone with four points or more marks 45 % of customers and finds 83 % of all churners at 49 % precision.

The score is not perfectly ordered — three of its eight steps go down rather than up — so the hand-picked weights are not optimal. It is still the number a model has to beat.

---

## 10. The revenue view

- Churners are 26.5 % of customers but were paying **30.5 % of monthly revenue** (139,131 of 456,117). The average churner paid 21.5 % more than the average stayer.
- **72.2 % of the revenue lost to churn came from fiber customers on month-to-month contracts.** Customers without internet account for 1.7 %.
- The top fifth of customers by monthly charge starts at 94.25. Among them, the 653 on month-to-month contracts churned at 53.9 % — a real and sizeable "high value, high risk" group.

![Lost revenue by segment](figures/telco_15_lost_revenue_by_segment.svg)

Revenue is not profit: nothing is known about costs or margins. The dataset states no currency. "Annual" figures are twelve times the current monthly charge.

---

## 11. Leakage and fairness

**Leakage.** No column gives the answer away: the best single predictor has an AUC of 0.74, no category level is all-churn or nearly no-churn, and identical customers with different outcomes exist. The only value that guarantees an outcome is `tenure = 0` (11 customers, none churned). What the data cannot show is whether contract and payment columns were recorded before a customer left or as of their last day; that is an assumption.

**Personal attributes.**

| Attribute | Churn gap | Can be guessed from non-personal columns (AUC) |
|---|---|---|
| Gender | None (26.9 % vs 26.2 %) | 0.49 — no |
| Senior citizen | 41.7 % vs 23.6 % | 0.75 — partly |
| Partner | 19.7 % vs 33.0 % | 0.72 — partly |
| Dependents | 15.5 % vs 31.3 % | 0.67 — partly |

Gender carries no signal and cannot be reconstructed from anything else, so leaving it out truly removes it at no cost. The other three can be partly reconstructed from service, contract and payment columns: dropping them from a model would not remove their influence. Fairness therefore has to be checked on a finished model's outputs, not settled by the choice of inputs.

---

## 12. Screening candidate features

Twenty-one derived columns were tested two ways: alone, and added to the 19 original predictors in two untuned reference models (10-fold cross-validation, identical splits).

![Candidate feature screening](figures/telco_16_candidate_feature_screening.svg)

- Reference models on the original columns: logistic regression AUC 0.845, gradient boosting 0.847. The points score reaches 0.817.
- **For a linear model, only the shape of tenure helps.** `log_tenure` adds +0.005 and improves 9 of 10 folds; with it the logistic regression reaches 0.850, level with the tree model.
- **For a tree model, nothing helps.**
- Several candidates look strong alone and add nothing: number of add-ons (AUC 0.64 alone), month-to-month-and-fiber (0.72), price-history features. They repackage columns the model already has.

Two consequences. The step from a readable rule to a model is worth about 0.03 AUC — real but modest. And a linear and a tree model are practically tied, which suggests there is little complex structure left to exploit.

---

## 13. Decisions

Decisions that shape the dashboard and this report are settled. Decisions about modelling are recorded as a working plan: the evidence favours one option, but each is an empirical question to be settled by trying both when the models are built.

| Topic | Decision or plan | Status |
|---|---|---|
| 11 unbilled customers | `TotalCharges` = 0 for descriptive work; exclude from model training and evaluation | Applied in the export; model part planned |
| Binary coding | 0/1 for models, `Yes`/`No` for the dashboard | Applied in the export; model part planned |
| "No internet / phone service" levels | Recode to `No` for models; keep as labels for the dashboard | Applied in the export; model part planned |
| 42 identical profiles | Keep; keep each group on one side of any train/test split | Planned |
| `TotalCharges` | Drop for linear models, keep for tree models | Planned |
| `MonthlyCharges` and services | Both for tree models; services only for linear models | Planned |
| Metrics | ROC-AUC and PR-AUC; precision and recall at the chosen threshold; a business-value metric | Planned |
| Imbalance | Class weights by default; compare with threshold tuning | Planned |
| Engineered features | `log_tenure` for linear models; nothing else for prediction | Planned |
| Personal attributes | Drop `gender`; keep the others; audit model outputs by group | Planned |
| Key segment | Report fiber + month-to-month separately everywhere | Settled |
| Raw versus adjusted gaps | Show adjusted comparisons alongside raw ones; no causal wording | Settled |
| Benchmark | Report every model as a gain over the points score (AUC 0.817) | Settled |
| Value axis | Annual revenue; "high value" = top 20 % (monthly charge of 94.25 or more) | Settled |

---

## 14. What changed from the first version of this EDA

The first version reached several conclusions from raw bar charts that this analysis does not support.

| Earlier conclusion | What the data shows |
|---|---|
| Payment method matters because automatic payment creates switching friction | Mailed check is manual too and behaves like the automatic methods. The gap is specific to electronic check |
| Customers with partners churn less because they share infrastructure | The partner gap vanishes once contract and tenure are held fixed (odds ratio 0.98) |
| Paperless billing marks "digital natives" who shop around | Most of the gap is fiber: 77 % of fiber customers use paperless billing |
| Higher monthly charges cause more churn | True across all customers, reversed inside every internet type |
| Senior citizens are a leading signal | Sixteenth of nineteen predictors; most of the gap is fiber (73 % of seniors are on fiber) |
| Payment method is the third-strongest predictor | Seventh; online security and tech support rank third and fourth |
| "These three features alone explain the majority of churn variance" | Not tested then. A four-condition score reaches AUC 0.82; full models reach 0.85 |
| Engineer `avg_monthly_charge`, `num_addons`, `is_new_customer` | Tested: none adds predictive value beyond the original columns, except the shape of tenure for linear models |

---

## 15. Limits

- **One snapshot, no dates.** Tenure for a churner is the time until they left; for a stayer, the time so far. Nothing here is a churn rate per month or year, and nothing can be said about trends.
- **Associations, not causes.** No finding shows what would happen if a customer's contract, product or payment method were changed.
- **Revenue, not profit**, in an unstated currency.
- **The reference models are untuned.** Their scores indicate direction and scale, not final performance.
- **Recording time is unknown.** Whether account columns reflect the customer before or at the time of leaving cannot be verified from the file.

---

## 16. Files

**Figures** (`reports/figures/`, SVG): `telco_01_total_vs_expected_charges`, `telco_02_churn_distribution`, `telco_03_numeric_distributions`, `telco_04_categorical_distributions`, `telco_05_churn_rate_by_category`, `telco_06_numeric_by_churn`, `telco_07_churn_rate_by_tenure_and_charges`, `telco_08_single_feature_signal_ranking`, `telco_09_numeric_correlations`, `telco_10_categorical_associations`, `telco_11_numeric_by_category`, `telco_12_churn_rate_two_way`, `telco_13_adjusted_odds_ratios`, `telco_14_rule_based_risk_score`, `telco_15_lost_revenue_by_segment`, `telco_16_candidate_feature_screening`.

**Dashboard data** (`tableau/`, CSV):

| File | Rows | Content |
|---|---|---|
| `telco_customers.csv` | 7,043 | One row per customer: 21 original and 28 added columns |
| `telco_data_dictionary.csv` | 49 | Description and origin of every column |
| `telco_churn_by_level.csv` | 43 | Churn rate per category level with confidence interval |
| `telco_predictor_ranking.csv` | 19 | Predictors ranked by individual signal |
| `telco_adjusted_odds_ratios.csv` | 35 | Raw and adjusted odds ratios |
