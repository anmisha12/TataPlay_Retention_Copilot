import pandas as pd

subscribers = pd.read_csv("../data/clean/subscribers.csv")

print("Subscribers shape:", subscribers.shape)
print(subscribers.head())

recharges = pd.read_csv("../data/clean/recharges.csv")

print("Recharges shape:", recharges.shape)

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

print("Recharge dates converted successfully")

snapshot_date = pd.Timestamp("2026-03-31")

successful = recharges[
    recharges["status"] == "success"
].copy()

failed = recharges[
    recharges["status"] == "failed"
].copy()

success_counts = successful.groupby("subscriber_id").size()

failed_counts = failed.groupby("subscriber_id").size()

last_success = successful.groupby("subscriber_id")["recharge_date"].max()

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

from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=42
)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

from sklearn.linear_model import LogisticRegression

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train_processed, y_train)

val_predictions = logistic_model.predict(X_val_processed)

print("Logistic Regression trained successfully")

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

val_accuracy = accuracy_score(y_val, val_predictions)
val_precision = precision_score(y_val, val_predictions)
val_recall = recall_score(y_val, val_predictions)
val_f1 = f1_score(y_val, val_predictions)

print("Validation Accuracy:", val_accuracy)
print("Validation Precision:", val_precision)
print("Validation Recall:", val_recall)
print("Validation F1:", val_f1)



from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train_processed, y_train)

rf_val_predictions = rf_model.predict(X_val_processed)

print("Random Forest trained successfully")

rf_accuracy = accuracy_score(y_val, rf_val_predictions)
rf_precision = precision_score(y_val, rf_val_predictions)
rf_recall = recall_score(y_val, rf_val_predictions)
rf_f1 = f1_score(y_val, rf_val_predictions)

print("Random Forest Validation Accuracy:", rf_accuracy)
print("Random Forest Validation Precision:", rf_precision)
print("Random Forest Validation Recall:", rf_recall)
print("Random Forest Validation F1:", rf_f1)


from sklearn.dummy import DummyClassifier

baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train_processed, y_train)

baseline_predictions = baseline_model.predict(X_val_processed)

baseline_accuracy = accuracy_score(y_val, baseline_predictions)
baseline_f1 = f1_score(y_val, baseline_predictions)

print("Baseline Accuracy:", baseline_accuracy)
print("Baseline F1:", baseline_f1)


from sklearn.tree import DecisionTreeClassifier

print("\nDecision Tree Depth Experiment")

for depth in range(1, 11):
    tree_model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    tree_model.fit(X_train_processed, y_train)

    train_predictions = tree_model.predict(X_train_processed)
    val_predictions = tree_model.predict(X_val_processed)

    train_accuracy = accuracy_score(y_train, train_predictions)
    val_f1 = f1_score(y_val, val_predictions)

    print(
        "Depth:", depth,
        "| Train Accuracy:", round(train_accuracy, 3),
        "| Validation F1:", round(val_f1, 3)
    )

    from sklearn.model_selection import StratifiedKFold, GridSearchCV

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    logistic_pipeline = Pipeline([
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ])

    logistic_params = {
        "model__C": [0.01, 0.1, 1, 10, 100]
    }

    logistic_grid = GridSearchCV(
        logistic_pipeline,
        logistic_params,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    logistic_grid.fit(X_train_processed, y_train)

    print("\nLogistic Regression CV Results")
    print("Best C:", logistic_grid.best_params_)
    print("Best CV F1:", logistic_grid.best_score_)

    rf_pipeline = Pipeline([
        ("model", RandomForestClassifier(random_state=42))
    ])

    rf_params = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    }

    rf_grid = GridSearchCV(
        rf_pipeline,
        rf_params,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    rf_grid.fit(X_train_processed, y_train)

    print("\nRandom Forest CV Results")
    print("Best Parameters:", rf_grid.best_params_)
    print("Best CV F1:", rf_grid.best_score_)