# Tata Play Subscriber Retention & Support Copilot

## Project Overview

This project builds a data-driven Subscriber Retention and Support Copilot for Tata Play.

The project combines:

- Data cleaning and validation
- SQL-based feature generation
- Churn prediction
- Customer segmentation
- Revenue-at-risk prioritization
- LLM-based ticket classification
- Structured ticket extraction
- Retrieval-Augmented Generation (RAG)
- Policy-grounded retention briefs
- LLM reliability and validation checks

The project uses an offline deterministic mock LLM for reproducible testing and supports a live LLM mode through environment variables without hardcoding API keys.

---

# Project Structure

```text
TataPlay_Retention_Copilot/
│
├── data/
│   ├── clean/
│   │   ├── subscribers.csv
│   │   ├── recharges.csv
│   │   └── plans.csv
│   └── policies/
│       ├── cancellation_policy.txt
│       ├── plan_change_policy.txt
│       ├── recharge_and_refund_policy.txt
│       ├── retention_offers_policy.txt
│       └── technical_support_policy.txt
│
├── outputs/
│   ├── churn_model.joblib
│   ├── rag_eval.csv
│   ├── retention_briefs.jsonl
│   ├── retention_priority.csv
│   ├── segments.csv
│   ├── test_scores.csv
│   ├── ticket_classification.csv
│   └── ticket_extractions.jsonl
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── classifier_test.py
│   ├── copilot.py
│   ├── llm_client.py
│   ├── llm_client_test.py
│   ├── part_a.py
│   ├── part_b.py
│   ├── part_c.py
│   ├── part_d.py
│   ├── part_d_final_check.py
│   ├── rag.py
│   ├── retention_briefs.py
│   ├── structured_extraction.py
│   └── test_llm_client.py
│
├── .gitignore
├── generate_data.py
├── mock_llm.py
├── README.md
└── requirements.txt
```

---

# Part A — Data Foundation

## Subscriber Data Cleaning

The raw subscriber dataset contained:

- 2,415 rows
- 15 duplicate rows
- 2,400 unique subscribers
- Missing age values
- Missing payment mode values
- Missing next-cycle recharge values
- Invalid age values
- Multiple city spellings

After cleaning:

- Final subscribers: **2,400**
- Unique subscriber IDs: **2,400**
- Churned subscribers: **514**
- Non-churned subscribers: **1,886**
- Churn rate: **21.42%**

### Clean city distribution

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

### Auto-renew distribution

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

The cleaned subscriber dataset was saved to:

```text
data/clean/subscribers.csv
```

---

## Recharge Data Cleaning

The raw recharge dataset contained:

- 13,055 rows
- 60 duplicate rows
- 12,995 unique recharge IDs before orphan removal
- 10 orphan subscriber IDs
- Non-numeric recharge amounts requiring repair
- Multiple raw status spellings

After cleaning:

- Final recharge rows: **12,985**
- Unique recharge IDs: **12,985**
- Repaired non-numeric amount rows: **364**
- Missing recharge amounts remaining: **0**
- Invalid dates: **0**

### Recharge status distribution

| Status | Count |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

The cleaned recharge dataset was saved to:

```text
data/clean/recharges.csv
```

---

# Part B — Churn Prediction

## Feature Engineering

Recharge behaviour features were created using the snapshot date:

```text
2026-03-31
```

Key recharge features included:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

The final modelling dataset contained:

- 12 numeric features
- 4 categorical features
- 31 processed columns after preprocessing

Numeric features were imputed using the training-set median and scaled.

Categorical features were imputed using the most frequent value and one-hot encoded.

The preprocessing pipeline was fitted on the training data only.

### Dataset split

| Dataset | Rows |
|---|---:|
| Train | 1,440 |
| Validation | 480 |
| Test | 480 |

The split was stratified by churn.

---

## Baseline Models

### Logistic Regression

Validation results:

- Accuracy: **0.8333**
- Precision: **0.6456**
- Recall: **0.4951**
- F1: **0.5604**

### Random Forest

Validation results:

- Accuracy: **0.7729**
- Precision: **0.4826**
- Recall: **0.8058**
- F1: **0.6036**

---

## Threshold Tuning

The business cost of false positives and false negatives was evaluated across thresholds.

The best validation threshold was:

```text
0.50
```

Minimum validation cost:

```text
₹50,700
```

---

## Final Test Evaluation

Using the selected threshold:

- Accuracy: **0.7563**
- Precision: **0.4598**
- Recall: **0.7767**
- F1: **0.5776**

Confusion matrix:

```text
[[283, 94],
 [ 23, 80]]
```

---

## Leakage and Preprocessing Audits

A deliberate leakage experiment produced:

- Leakage Accuracy: **0.98125**
- Leakage F1: **0.95694**

This demonstrated why leakage checks are important.

Preprocessing audit:

- Output columns: **31**
- Learned median age: **38.0**
- Training scaler mean tenure: **22.6528**
- Full-data mean tenure: **22.46**
- Missing values after preprocessing: **0** for train, validation and test

---

## Hyperparameter Tuning

### Logistic Regression

Best parameters:

```text
C = 0.1
class_weight = balanced
```

Best cross-validation F1:

```text
0.601893
```

### Random Forest

Best parameters:

```text
class_weight = balanced
max_depth = 4
min_samples_leaf = 4
n_estimators = 300
```

Best cross-validation F1:

```text
0.601449
```

### Tuned validation comparison

| Model | Validation F1 |
|---|---:|
| Tuned Logistic Regression | 0.5614 |
| Tuned Random Forest | 0.5795 |

The selected model was the **Random Forest**.

The model was saved to:

```text
outputs/churn_model.joblib
```

Reload verification confirmed:

```text
Predictions identical after reload: True
```

Test scores were saved to:

```text
outputs/test_scores.csv
```

---

## Model Explanation

The five most important Random Forest features were:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.3050 |
| n_success_6m | 0.1314 |
| tenure_months | 0.0803 |
| auto_renew_Yes | 0.0792 |
| auto_renew_No | 0.0713 |

The strongest positive Logistic Regression coefficient was for:

```text
support_calls_90d
```

---

# Part C — Customer Segmentation and Revenue Risk

## Customer Segmentation

K-Means clustering was evaluated for:

```text
K = 2 to 8
```

The selected number of clusters was:

```text
K = 3
```

The segmentation used standardized:

- Tenure
- Hours watched per week
- Monthly recharge amount

### Final segments

| Segment | Name | Subscribers |
|---:|---|---:|
| 0 | High Value Engaged | 651 |
| 1 | Low Engagement Loyal | 717 |
| 2 | New Low Engagement | 1,032 |

The final segment assignments were saved to:

```text
outputs/segments.csv
```

---

## Relationships Between Customer Variables

Correlation results:

- Tenure vs hours watched: **0.4154**
- Tenure vs monthly recharge: **0.2897**
- Hours watched vs monthly recharge: **0.7262**

A linear regression predicting monthly recharge from tenure and hours watched produced:

- R²: **0.52737**
- Tenure coefficient: **18.2044**
- Intercept: **223.0837**

A Lasso model showed that monthly recharge explained nearly all of the predictive signal in this setup, with a normalized contribution of approximately:

```text
0.999853
```

Cluster stability was also checked using multiple random seeds, with consistent cluster assignments up to label permutation.

---

## Retention Priority

The retention-priority table contains the top:

```text
15 subscribers
```

The total revenue at risk for these priority subscribers is:

```text
₹11,111.65
```

The priority output was saved to:

```text
outputs/retention_priority.csv
```

---

# Part D — Support Copilot

## Reliable LLM Client

`src/llm_client.py` implements:

```text
call_llm(messages, temperature=0.0, max_tokens=300)
```

The client supports:

- Offline mock mode by default
- Live mode through environment variables
- Bearer authentication
- JSON request payloads
- HTTP 429 retry handling
- Exponential backoff
- Clear errors for HTTP 400, 401 and 404
- `finish_reason = length` detection
- No hardcoded live API key

The retry test successfully demonstrated:

```text
30 successful calls
33 total POST calls
3 rate-limit responses recovered
```

---

# Ticket Classification

Three prompt strategies were evaluated:

1. Weak prompt
2. Strong zero-shot prompt
3. Few-shot prompt

There were:

```text
146 readable tickets
```

### Results

| Prompt | Valid | Correct |
|---|---:|---:|
| Weak | 0/146 | 0 |
| Zero-shot | 146/146 | 123/146 |
| Few-shot | 146/146 | 142/146 |

Few-shot accuracy:

```text
97.26%
```

The few-shot approach performed substantially better.

The classification output was saved to:

```text
outputs/ticket_classification.csv
```

The remaining errors involved tickets containing multiple or overlapping intents. More representative multi-intent examples and an explicit primary-intent rule would be useful improvements.

Chain-of-thought reasoning was not necessary for this constrained classification task because it would increase token usage without providing enough additional value.

---

# Structured Ticket Extraction

A Pydantic schema was used to validate:

- `subscriber_id`
- `category`
- `urgency`
- `wants_refund`

Allowed categories were:

```text
billing
signal
plan_change
cancellation
other
```

Urgency was constrained to:

```text
1 to 5
```

The extraction process used validation and retry handling.

Final results:

- Total tickets: **150**
- Valid: **146**
- Manual review: **4**

The output was saved to:

```text
outputs/ticket_extractions.jsonl
```

The four manual-review tickets were:

```text
T0018
T0059
T0104