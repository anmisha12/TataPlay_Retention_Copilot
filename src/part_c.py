import pandas as pd

# LOAD CLEAN DATA
subscribers = pd.read_csv("../data/clean/subscribers.csv")

print("Subscribers shape:", subscribers.shape)
print(subscribers.head())

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# KMEANS SEGMENTATION
segment_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_segment = subscribers[segment_features].copy()

# Handle missing values
X_segment = X_segment.fillna(X_segment.median())

# Standardize features
scaler = StandardScaler()
X_segment_scaled = scaler.fit_transform(X_segment)

print("\n===== KMeans Segmentation =====")

results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_segment_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_segment_scaled, labels)

    results.append({
        "k": k,
        "inertia": inertia,
        "silhouette": silhouette
    })

    print(
        "K:", k,
        "| Inertia:", round(inertia, 1),
        "| Silhouette:", round(silhouette, 3)
    )

    # FINAL K = 3 SEGMENTATION
print("\n===== Final K=3 Segmentation =====")

final_kmeans = KMeans(
    n_clusters=3,
    n_init=10,
    random_state=42
)

subscribers["segment"] = final_kmeans.fit_predict(X_segment_scaled)

print("Segment counts:")
print(subscribers["segment"].value_counts().sort_index())

# SEGMENT PROFILING
print("\n===== Segment Profiles =====")

segment_profile = subscribers.groupby("segment")[segment_features].mean()

print(segment_profile)

# SEGMENT NAMES
segment_names = {
    0: "High Value Engaged",
    1: "Low Engagement Loyal",
    2: "New Low Engagement"
}

subscribers["segment_name"] = subscribers["segment"].map(segment_names)

print("\n===== Segment Names =====")
print(subscribers["segment_name"].value_counts())

# CORRELATION ANALYSIS
print("\n===== Correlation Analysis =====")

correlation = subscribers[segment_features].corr()

print(correlation)

# REGRESSION ANALYSIS
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print("\n===== Regression Analysis =====")

X_reg = subscribers[["hours_watched_per_week"]]
y_reg = subscribers["monthly_recharge_inr"]

reg_model = LinearRegression()
reg_model.fit(X_reg, y_reg)

y_pred = reg_model.predict(X_reg)

print("Coefficient:", reg_model.coef_[0])
print("Intercept:", reg_model.intercept_)
print("R2 Score:", r2_score(y_reg, y_pred))

# LASSO REGRESSION
from sklearn.linear_model import Lasso

print("\n===== Lasso Regression =====")

X_lasso = subscribers[segment_features].copy()
X_lasso = X_lasso.fillna(X_lasso.median())

y_lasso = subscribers["monthly_recharge_inr"]

lasso = Lasso(alpha=10)
lasso.fit(X_lasso, y_lasso)

lasso_results = pd.DataFrame({
    "feature": segment_features,
    "coefficient": lasso.coef_
})

print(lasso_results)
print("\nFeatures with zero coefficients:")
print(
    lasso_results[
        lasso_results["coefficient"].abs() < 1e-8
    ]
)

# SEGMENT STABILITY
print("\n===== Segment Stability =====")

stability_results = []

for seed in [0, 1, 2, 42, 99]:

    model = KMeans(
        n_clusters=3,
        n_init=10,
        random_state=seed
    )

    labels = model.fit_predict(X_segment_scaled)

    stability_results.append({
        "seed": seed,
        "segment_0": sum(labels == 0),
        "segment_1": sum(labels == 1),
        "segment_2": sum(labels == 2),
        "inertia": model.inertia_
    })

stability_df = pd.DataFrame(stability_results)

print(stability_df)

# SAVE SEGMENTS
import os

os.makedirs("../outputs", exist_ok=True)

segments_output = subscribers[
    ["subscriber_id", "segment", "segment_name"]
].copy()

segments_output.to_csv(
    "../outputs/segments.csv",
    index=False
)

print("\n===== Segments Saved =====")
print("File: ../outputs/segments.csv")
print("Rows:", len(segments_output))


# REVENUE AT RISK
print("\n===== Revenue at Risk =====")

import joblib
from sklearn.linear_model import Ridge

# Load Part B test scores
test_scores = pd.read_csv("../outputs/test_scores.csv")

# Identify Part B test subscribers
test_ids = set(test_scores["subscriber_id"])

# Train Ridge only on subscribers outside the Part B test set
revenue_train = subscribers[
    (~subscribers["subscriber_id"].isin(test_ids)) &
    (subscribers["next_cycle_recharge_inr"].notna())
].copy()

# Part B test subscribers
revenue_test = subscribers[
    subscribers["subscriber_id"].isin(test_ids)
].copy()

# Features for revenue prediction
recharge_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_revenue_train = revenue_train[recharge_features].copy()
X_revenue_test = revenue_test[recharge_features].copy()

# Impute using training data medians only
revenue_medians = X_revenue_train.median()

X_revenue_train = X_revenue_train.fillna(revenue_medians)
X_revenue_test = X_revenue_test.fillna(revenue_medians)

y_revenue_train = revenue_train["next_cycle_recharge_inr"]

# Train Ridge
ridge_model = Ridge(alpha=1.0)

ridge_model.fit(
    X_revenue_train,
    y_revenue_train
)

# Predict next-cycle recharge for test subscribers
predicted_recharge = ridge_model.predict(X_revenue_test)

# Match churn probabilities to subscriber IDs
test_scores_indexed = test_scores.set_index("subscriber_id")

revenue_test = revenue_test.set_index("subscriber_id")

retention_priority = pd.DataFrame({
    "subscriber_id": revenue_test.index,
    "churn_probability":
        test_scores_indexed.loc[
            revenue_test.index,
            "churn_probability"
        ],
    "predicted_next_recharge_inr": predicted_recharge,
    "segment_name": revenue_test["segment_name"],
    "churned": revenue_test["churned"]
})

# Calculate revenue at risk
retention_priority["revenue_at_risk_inr"] = (
    retention_priority["churn_probability"]
    * retention_priority["predicted_next_recharge_inr"]
)

# Put columns in required order
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Highest revenue at risk first
retention_priority = retention_priority.sort_values(
    "revenue_at_risk_inr",
    ascending=False
)

# Save top 15
retention_priority.head(15).to_csv(
    "../outputs/retention_priority.csv",
    index=False
)

print("\nTop 15 Retention Priorities:")
print(retention_priority.head(15))

print("\nFile saved: ../outputs/retention_priority.csv")

# FINAL PART C CHECK
print("\n===== FINAL PART C CHECK =====")

segments_check = pd.read_csv("../outputs/segments.csv")
priority_check = pd.read_csv("../outputs/retention_priority.csv")

print("segments.csv shape:", segments_check.shape)
print("segments.csv columns:", list(segments_check.columns))

print("retention_priority.csv shape:", priority_check.shape)
print("retention_priority.csv columns:", list(priority_check.columns))


priority = pd.read_csv("../outputs/retention_priority.csv")

print("\nTotal revenue at risk:")
print(priority["revenue_at_risk_inr"].sum())

print("\nRetention priority shape:")
print(priority.shape)