import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# LOAD DATA
# ============================================================

subscribers = pd.read_csv("../data/clean/subscribers.csv")

print("Subscribers shape:", subscribers.shape)
print(subscribers.head())

recharges = pd.read_csv("../data/clean/recharges.csv")

print("Recharges shape:", recharges.shape)

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

print("Recharge dates converted successfully")


# ============================================================
# CREATE RECHARGE FEATURES
# ============================================================

snapshot_date = pd.Timestamp("2026-03-31")

successful = recharges[
    recharges["status"] == "success"
].copy()

failed = recharges[
    recharges["status"] == "failed"
].copy()

success_counts = successful.groupby(
    "subscriber_id"
).size()

failed_counts = failed.groupby(
    "subscriber_id"
).size()

last_success = successful.groupby(
    "subscriber_id"
)["recharge_date"].max()


subscribers["n_success_6m"] = (
    subscribers["subscriber_id"]
    .map(success_counts)
    .fillna(0)
)

subscribers["n_failed_6m"] = (
    subscribers["subscriber_id"]
    .map(failed_counts)
    .fillna(0)
)

subscribers["recency_days"] = (
    snapshot_date
    - subscribers["subscriber_id"].map(last_success)
).dt.days

print("Recharge features created")

print(
    subscribers[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days"
        ]
    ].head(10)
)


# ============================================================
# DEFINE FEATURES
# ============================================================

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

target = "churned"

print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))


feature_columns = numeric_features + categorical_features

X = subscribers[feature_columns]
y = subscribers[target]

print("X shape:", X.shape)
print("y shape:", y.shape)

print("Churn counts:")
print(y.value_counts())


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X_train_temp, X_test, y_train_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_temp,
    y_train_temp,
    test_size=0.25,
    stratify=y_train_temp,
    random_state=42
)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

print("Train churn counts:")
print(y_train.value_counts())

print("Validation churn counts:")
print(y_val.value_counts())

print("Test churn counts:")
print(y_test.value_counts())


# ============================================================
# PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("Preprocessing complete")
print("Train processed shape:", X_train_processed.shape)
print("Validation processed shape:", X_val_processed.shape)
print("Test processed shape:", X_test_processed.shape)


# ============================================================
# LOGISTIC REGRESSION BASELINE
# ============================================================

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(
    X_train_processed,
    y_train
)

logistic_val_predictions = logistic_model.predict(
    X_val_processed
)

logistic_val_accuracy = accuracy_score(
    y_val,
    logistic_val_predictions
)

logistic_val_precision = precision_score(
    y_val,
    logistic_val_predictions
)

logistic_val_recall = recall_score(
    y_val,
    logistic_val_predictions
)

logistic_val_f1 = f1_score(
    y_val,
    logistic_val_predictions
)

logistic_confusion = confusion_matrix(
    y_val,
    logistic_val_predictions
)

print("\n===== Logistic Regression Baseline =====")
print("Validation Accuracy:", logistic_val_accuracy)
print("Validation Precision:", logistic_val_precision)
print("Validation Recall:", logistic_val_recall)
print("Validation F1:", logistic_val_f1)
print("Validation Confusion Matrix:")
print(logistic_confusion)


# ============================================================
# RANDOM FOREST BASELINE
# ============================================================

rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=4,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(
    X_train_processed,
    y_train
)

rf_val_predictions = rf_model.predict(
    X_val_processed
)

rf_accuracy = accuracy_score(
    y_val,
    rf_val_predictions
)

rf_precision = precision_score(
    y_val,
    rf_val_predictions
)

rf_recall = recall_score(
    y_val,
    rf_val_predictions
)

rf_f1 = f1_score(
    y_val,
    rf_val_predictions
)

rf_confusion = confusion_matrix(
    y_val,
    rf_val_predictions
)

print("\n===== Random Forest Baseline =====")
print("Validation Accuracy:", rf_accuracy)
print("Validation Precision:", rf_precision)
print("Validation Recall:", rf_recall)
print("Validation F1:", rf_f1)
print("Validation Confusion Matrix:")
print(rf_confusion)


# ============================================================
# THRESHOLD TUNING
# ============================================================

print("\n===== Threshold Tuning =====")

rf_val_probabilities = rf_model.predict_proba(
    X_val_processed
)[:, 1]

threshold_results = []

for threshold in [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60
]:

    predictions = (
        rf_val_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions
    ).ravel()

    cost = (
        fn * 1200
    ) + (
        fp * 300
    )

    threshold_results.append({
        "threshold": threshold,
        "FP": fp,
        "FN": fn,
        "cost": cost
    })

    print(
        "Threshold:", threshold,
        "| FP:", fp,
        "| FN:", fn,
        "| Cost: ₹", cost
    )


best_threshold_result = min(
    threshold_results,
    key=lambda x: x["cost"]
)

best_threshold = best_threshold_result["threshold"]

print("\nBest Threshold:", best_threshold)
print(
    "Minimum Validation Cost: ₹",
    best_threshold_result["cost"]
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n===== Final Test Evaluation =====")

rf_test_probabilities = rf_model.predict_proba(
    X_test_processed
)[:, 1]

rf_test_predictions = (
    rf_test_probabilities >= best_threshold
).astype(int)

test_accuracy = accuracy_score(
    y_test,
    rf_test_predictions
)

test_precision = precision_score(
    y_test,
    rf_test_predictions
)

test_recall = recall_score(
    y_test,
    rf_test_predictions
)

test_f1 = f1_score(
    y_test,
    rf_test_predictions
)

test_confusion = confusion_matrix(
    y_test,
    rf_test_predictions
)

print("Test Accuracy:", test_accuracy)
print("Test Precision:", test_precision)
print("Test Recall:", test_recall)
print("Test F1:", test_f1)
print("Test Confusion Matrix:")
print(test_confusion)


# LEAKAGE EXPERIMENT
print("\n===== Leakage Experiment =====")

leakage_features = numeric_features + categorical_features + [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X_leakage = subscribers[leakage_features]
y_leakage = subscribers[target]

X_leak_train_temp, X_leak_test, y_leak_train_temp, y_leak_test = train_test_split(
    X_leakage,
    y_leakage,
    test_size=0.2,
    stratify=y_leakage,
    random_state=42
)

X_leak_train, X_leak_val, y_leak_train, y_leak_val = train_test_split(
    X_leak_train_temp,
    y_leak_train_temp,
    test_size=0.25,
    stratify=y_leak_train_temp,
    random_state=42
)

leakage_numeric = numeric_features + ["next_cycle_recharge_inr"]
leakage_categorical = categorical_features + ["closure_request_logged"]

leakage_preprocessor = ColumnTransformer([
    ("numeric",
     Pipeline([
         ("imputer", SimpleImputer(strategy="median")),
         ("scaler", StandardScaler())
     ]),
     leakage_numeric),

    ("categorical",
     Pipeline([
         ("imputer", SimpleImputer(strategy="most_frequent")),
         ("onehot", OneHotEncoder(handle_unknown="ignore"))
     ]),
     leakage_categorical)
])

X_leak_train_processed = leakage_preprocessor.fit_transform(X_leak_train)
X_leak_test_processed = leakage_preprocessor.transform(X_leak_test)

leakage_rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=4,
    random_state=42,
    class_weight="balanced"
)

leakage_rf.fit(X_leak_train_processed, y_leak_train)

leakage_predictions = leakage_rf.predict(X_leak_test_processed)

print("Leakage Accuracy:",
      accuracy_score(y_leak_test, leakage_predictions))

print("Leakage F1:",
      f1_score(y_leak_test, leakage_predictions))



# PREPROCESSING AUDIT
print("\n===== Preprocessing Audit =====")

feature_names = preprocessor.get_feature_names_out()

print("Number of output columns:", len(feature_names))
print("First 10 output columns:")
print(feature_names[:10])

age_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
learned_age_median = age_imputer.statistics_[numeric_features.index("age")]

scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
tenure_mean_train = scaler.mean_[numeric_features.index("tenure_months")]

full_data_tenure_mean = X["tenure_months"].mean()

print("Learned median age:", learned_age_median)
print("Training scaler mean tenure:", tenure_mean_train)
print("Full-data mean tenure:", full_data_tenure_mean)

print("Missing values after preprocessing:")
print("Train:", pd.DataFrame(X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed).isna().sum().sum())
print("Validation:", pd.DataFrame(X_val_processed.toarray() if hasattr(X_val_processed, "toarray") else X_val_processed).isna().sum().sum())
print("Test:", pd.DataFrame(X_test_processed.toarray() if hasattr(X_test_processed, "toarray") else X_test_processed).isna().sum().sum())



# HYPERPARAMETER TUNING
print("\n===== Hyperparameter Tuning =====")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Logistic Regression Pipeline
logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

logistic_grid = {
    "model__C": [0.1, 1, 10],
    "model__class_weight": [None, "balanced"]
}

logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

print("\nLogistic Regression Best Parameters:")
print(logistic_search.best_params_)

print("Logistic Regression Best CV F1:")
print(logistic_search.best_score_)


# Random Forest Pipeline
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_grid = {
    "model__n_estimators": [200, 300],
    "model__max_depth": [4, 6, None],
    "model__min_samples_leaf": [1, 4, 8],
    "model__class_weight": [None, "balanced"]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

print("\nRandom Forest Best Parameters:")
print(rf_search.best_params_)

print("Random Forest Best CV F1:")
print(rf_search.best_score_)


# COMPARE TUNED MODELS ON VALIDATION SET
print("\n===== Tuned Model Validation Comparison =====")

logistic_val_tuned_predictions = logistic_search.predict(X_val)
rf_val_tuned_predictions = rf_search.predict(X_val)

logistic_tuned_f1 = f1_score(
    y_val,
    logistic_val_tuned_predictions
)

rf_tuned_f1 = f1_score(
    y_val,
    rf_val_tuned_predictions
)

print("Tuned Logistic Regression Validation F1:", logistic_tuned_f1)
print("Tuned Random Forest Validation F1:", rf_tuned_f1)

if logistic_tuned_f1 > rf_tuned_f1:
    best_model = logistic_search.best_estimator_
    best_model_name = "Logistic Regression"
    best_validation_f1 = logistic_tuned_f1
else:
    best_model = rf_search.best_estimator_
    best_model_name = "Random Forest"
    best_validation_f1 = rf_tuned_f1

print("Best Model:", best_model_name)
print("Best Validation F1:", best_validation_f1)


# MODEL EXPLANATION
print("\n===== Model Explanation =====")

# Best Random Forest
best_rf_model = rf_search.best_estimator_

rf_preprocessor = best_rf_model.named_steps["preprocessor"]
rf_model_final = best_rf_model.named_steps["model"]

rf_feature_names = rf_preprocessor.get_feature_names_out()
rf_importances = rf_model_final.feature_importances_

rf_importance_df = pd.DataFrame({
    "feature": rf_feature_names,
    "importance": rf_importances
}).sort_values(
    "importance",
    ascending=False
)

print("\nTop 5 Random Forest Features:")
print(rf_importance_df.head(5))


# Logistic Regression signs
best_logistic_model = logistic_search.best_estimator_

logistic_preprocessor = best_logistic_model.named_steps["preprocessor"]
logistic_model_final = best_logistic_model.named_steps["model"]

logistic_feature_names = logistic_preprocessor.get_feature_names_out()
logistic_coefficients = logistic_model_final.coef_[0]

logistic_signs_df = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": logistic_coefficients
})

logistic_signs_df["sign"] = logistic_signs_df["coefficient"].apply(
    lambda x: "positive" if x > 0 else "negative"
)

print("\nLogistic Regression Feature Signs:")
print(
    logistic_signs_df.sort_values(
        "coefficient",
        ascending=False
    ).head(10)
)


# SAVE FINAL MODEL
import joblib

model_path = "../outputs/churn_model.joblib"

joblib.dump(best_model, model_path)

print("\n===== Model Saved =====")
print("Saved model to:", model_path)

# SAVE TEST SCORES
print("\n===== Saving Test Scores =====")

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_scores = pd.DataFrame({
    "subscriber_id": subscribers.loc[X_test.index, "subscriber_id"],
    "churn_probability": test_probabilities,
    "churned": y_test
})

test_scores = test_scores.sort_values("subscriber_id")

test_scores.to_csv(
    "../outputs/test_scores.csv",
    index=False
)

print("Test scores saved successfully")
print("Rows:", len(test_scores))
print("Columns:", list(test_scores.columns))
print("Saved to: ../outputs/test_scores.csv")

# RELOAD MODEL AND VERIFY PREDICTIONS
print("\n===== Model Reload Verification =====")

loaded_model = joblib.load("../outputs/churn_model.joblib")

original_predictions = best_model.predict(X_test)
loaded_predictions = loaded_model.predict(X_test)

same_predictions = (original_predictions == loaded_predictions).all()

print("Predictions identical after reload:", same_predictions)