import os
import json
import sqlite3
import pandas as pd


# ---------------------------------------------------------
# 1. Load project data
# ---------------------------------------------------------

subscribers = pd.read_csv(
    "../data/clean/subscribers.csv"
)

retention_priority = pd.read_csv(
    "../outputs/retention_priority.csv"
)

print("Subscribers:", subscribers.shape)
print("Retention priority:", retention_priority.shape)


# ---------------------------------------------------------
# 2. Load recharge data into SQLite
# ---------------------------------------------------------

recharges = pd.read_csv(
    "../data/clean/recharges.csv"
)

connection = sqlite3.connect(":memory:")

recharges.to_sql(
    "recharges",
    connection,
    index=False,
    if_exists="replace"
)

print("Recharges loaded into SQLite:", recharges.shape)

# ---------------------------------------------------------
# 3. Calculate SQL features
# ---------------------------------------------------------

query = """
SELECT
    subscriber_id,
    COUNT(*) AS n_recharges_6m,
    SUM(
        CASE
            WHEN status = 'success' THEN 1
            ELSE 0
        END
    ) AS n_success_6m,
    SUM(
        CASE
            WHEN status = 'failed' THEN 1
            ELSE 0
        END
    ) AS n_failed_6m
FROM recharges
GROUP BY subscriber_id
"""

sql_features = pd.read_sql_query(
    query,
    connection
)

print("\nSQL features shape:", sql_features.shape)

print("\nSQL features preview:")

print(
    sql_features.head()
)

# ---------------------------------------------------------
# 4. Add tenure and SQL features
# ---------------------------------------------------------

copilot_data = retention_priority.merge(
    subscribers[
        [
            "subscriber_id",
            "tenure_months"
        ]
    ],
    on="subscriber_id",
    how="left"
)

copilot_data = copilot_data.merge(
    sql_features,
    on="subscriber_id",
    how="left"
)

copilot_data[
    [
        "n_recharges_6m",
        "n_success_6m",
        "n_failed_6m"
    ]
] = copilot_data[
    [
        "n_recharges_6m",
        "n_success_6m",
        "n_failed_6m"
    ]
].fillna(0)

print("\nCopilot data shape:", copilot_data.shape)

print("\nCopilot data preview:")

print(
    copilot_data[
        [
            "subscriber_id",
            "tenure_months",
            "n_recharges_6m",
            "n_success_6m",
            "n_failed_6m"
        ]
    ].head()
)

# ---------------------------------------------------------
# 5. Load churn model
# ---------------------------------------------------------

import joblib

model_path = "../outputs/churn_model.joblib"

churn_model = joblib.load(
    model_path
)

print("\nChurn model loaded successfully.")

# ---------------------------------------------------------
# 6. Re-score priority subscribers
# ---------------------------------------------------------

priority_subscribers = subscribers[
    subscribers["subscriber_id"].isin(
        retention_priority["subscriber_id"]
    )
].copy()

# Use the EXACT same recharge feature logic as Part B
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)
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

snapshot_date = pd.Timestamp("2026-03-31")

priority_subscribers["n_success_6m"] = (
    priority_subscribers["subscriber_id"]
    .map(success_counts)
    .fillna(0)
)

priority_subscribers["n_failed_6m"] = (
    priority_subscribers["subscriber_id"]
    .map(failed_counts)
    .fillna(0)
)

priority_subscribers["recency_days"] = (
    snapshot_date
    - priority_subscribers["subscriber_id"].map(last_success)
).dt.days

print("\nModel features for re-scoring:")

print(
    priority_subscribers[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days"
        ]
    ].head()
)


# ---------------------------------------------------------
# Define the EXACT model features
# ---------------------------------------------------------

model_features = [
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
    "recency_days",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


# ---------------------------------------------------------
# Re-score using saved churn model
# ---------------------------------------------------------

rescored_probabilities = churn_model.predict_proba(
    priority_subscribers[model_features]
)[:, 1]


rescored = pd.DataFrame({
    "subscriber_id": priority_subscribers["subscriber_id"],
    "rescored_probability": rescored_probabilities
})


copilot_data = copilot_data.merge(
    rescored,
    on="subscriber_id",
    how="left"
)


# ---------------------------------------------------------
# Display re-scored probabilities
# ---------------------------------------------------------

print("\nRe-scored subscribers:")

print(
    copilot_data[
        [
            "subscriber_id",
            "churn_probability",
            "rescored_probability"
        ]
    ].head(15)
)

# ---------------------------------------------------------
# 7. Verify saved and re-scored probabilities
# ---------------------------------------------------------

copilot_data["probability_match"] = (
    copilot_data["churn_probability"].round(4)
    ==
    copilot_data["rescored_probability"].round(4)
)

print("\nProbability verification:")

print(
    copilot_data[
        [
            "subscriber_id",
            "churn_probability",
            "rescored_probability",
            "probability_match"
        ]
    ]
)

print(
    "\nAll probabilities agree to 4 decimals:",
    copilot_data["probability_match"].all()
)


# ---------------------------------------------------------
# 8. Assign risk bands
# ---------------------------------------------------------

def get_risk_band(probability):
    """Assign High, Medium, or Low risk based on churn probability."""
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    else:
        return "Low"


copilot_data["risk_band"] = (
    copilot_data["rescored_probability"]
    .apply(get_risk_band)
)

print("\nRisk bands:")

print(
    copilot_data[
        [
            "subscriber_id",
            "rescored_probability",
            "risk_band"
        ]
    ]
)

print("\nRisk band counts:")
print(copilot_data["risk_band"].value_counts())

# ---------------------------------------------------------
# 9. Add customer segment
# ---------------------------------------------------------

segments = pd.read_csv(
    "../outputs/segments.csv"
)

print("\nSegments loaded:")
print(segments.head())

# Keep only the segment information we need
segments_for_copilot = segments[
    [
        "subscriber_id",
        "segment",
        "segment_name"
    ]
].copy()

# Remove the existing segment_name from retention_priority
if "segment_name" in copilot_data.columns:
    copilot_data = copilot_data.drop(
        columns=["segment_name"]
    )

copilot_data = copilot_data.merge(
    segments_for_copilot,
    on="subscriber_id",
    how="left"
)

print("\nCopilot data with segments:")

print(
    copilot_data[
        [
            "subscriber_id",
            "rescored_probability",
            "risk_band",
            "segment",
            "segment_name"
        ]
    ]
)
# ---------------------------------------------------------
# 10. Load RAG policy retrieval
# ---------------------------------------------------------

from rag import retrieve

print("\nRAG retrieval test:")

test_question = "What is the cancellation fee?"

retrieved_chunks = retrieve(
    test_question,
    k=3
)

for i, chunk in enumerate(retrieved_chunks, start=1):
    print(f"\nResult {i}:")
    print("Source:", chunk["source"])
    print("Similarity:", round(chunk["similarity"], 3))
    print("Text:", chunk["text"][:200])



# ---------------------------------------------------------
# 11. Build retention brief
# ---------------------------------------------------------

from typing import Literal
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag import retrieve
from llm_client import call_llm


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the language model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def build_brief(subscriber_id):
    """Build and validate a retention brief for one priority subscriber."""

    row = copilot_data[
        copilot_data["subscriber_id"] == subscriber_id
    ].iloc[0]

    risk_band = row["risk_band"]
    tenure_months = int(row["tenure_months"])
    failed_recharges = int(row["n_failed_6m"])
    segment_name = row["segment_name"]

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    retrieved = retrieve(query, k=3)

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    system_message = """
RETENTION BRIEF

Reply with one JSON object only.
Use only the supplied policy context.
Do not invent or add policy information.
"""

    user_message = f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {failed_recharges}
segment: {segment_name}

POLICY CONTEXT:
{policy_context}"""

    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    reply = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    print("\nModel reply:")
    print(reply)

    brief = RetentionBrief.model_validate_json(reply)

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID consistency check failed.")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band consistency check failed.")

    valid_policy_files = {
        "cancellation_policy.txt",
        "plan_change_policy.txt",
        "recharge_and_refund_policy.txt",
        "retention_offers_policy.txt",
        "technical_support_policy.txt"
    }

    if brief.policy_source not in valid_policy_files:
        raise ValueError("Invalid policy source.")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": failed_recharges,
            "segment": segment_name
        },
        "brief": brief.model_dump()
    }


# Test one subscriber
test_subscriber = copilot_data.iloc[0]["subscriber_id"]

print("\nTesting build_brief:")
result = build_brief(test_subscriber)

print("\nValidated brief:")
print(result)


# ---------------------------------------------------------
# 12. Generate retention briefs for all priority subscribers
# ---------------------------------------------------------

os.makedirs("../outputs", exist_ok=True)

output_path = "../outputs/retention_briefs.jsonl"

brief_results = []

for subscriber_id in copilot_data["subscriber_id"]:

    print("\n" + "=" * 60)
    print("Processing:", subscriber_id)

    try:
        result = build_brief(subscriber_id)

        brief_results.append(result)

        print("Status: VALID")

    except Exception as error:
        print("Status: ERROR")
        print("Error:", error)


with open(output_path, "w", encoding="utf-8") as file:

    for result in brief_results:
        file.write(
            json.dumps(result)
            + "\n"
        )

print("\n" + "=" * 60)
print("Retention briefs saved:")
print(output_path)

print("\nValid briefs:", len(brief_results))


# ---------------------------------------------------------
# 13. Verify retention brief results
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("RETENTION BRIEF SUMMARY")
print("=" * 60)

# Load saved JSONL
saved_briefs = []

with open(output_path, "r", encoding="utf-8") as file:
    for line in file:
        saved_briefs.append(json.loads(line))

# Risk band counts
risk_counts = {}

for item in saved_briefs:
    risk = item["brief"]["risk_band"]
    risk_counts[risk] = risk_counts.get(risk, 0) + 1

print("\nRisk band counts:")
print(risk_counts)

# Recommended action counts
action_counts = {}

for item in saved_briefs:
    action = item["brief"]["recommended_action"]
    action_counts[action] = action_counts.get(action, 0) + 1

print("\nRecommended action counts:")

for action, count in action_counts.items():
    print(count, "->", action)

# Check policy source
policy_sources = set(
    item["brief"]["policy_source"]
    for item in saved_briefs
)

print("\nPolicy sources used:")
print(policy_sources)

# Final validation
print("\nTotal saved briefs:", len(saved_briefs))
print("All briefs have valid policy sources:",
      policy_sources.issubset({
          "cancellation_policy.txt",
          "plan_change_policy.txt",
          "recharge_and_refund_policy.txt",
          "retention_offers_policy.txt",
          "technical_support_policy.txt"
      }))



# ---------------------------------------------------------
# 14. Verify retention offer rules
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("RETENTION RULE VALIDATION")
print("=" * 60)

rule_errors = []

for item in saved_briefs:

    facts = item["facts"]
    brief = item["brief"]

    risk = facts["risk_band"]
    tenure = facts["tenure_months"]
    failed = facts["failed_recharges_6m"]
    action = brief["recommended_action"]

    if risk == "High" and failed >= 3:
        expected = "auto-renew"

    elif risk == "High" and tenure >= 12:
        expected = "discount"

    elif risk == "High":
        expected = "add-on"

    else:
        expected = "no offer"

    if expected == "auto-renew":
        correct = (
            "auto-renew setup call" in action
            and "7 day grace extension" in action
        )

    elif expected == "discount":
        correct = "15 percent" in action

    elif expected == "add-on":
        correct = "free add-on pack for 2 months" in action

    else:
        correct = "No retention offer" in action

    if not correct:
        rule_errors.append({
            "subscriber_id": facts["subscriber_id"],
            "risk_band": risk,
            "tenure": tenure,
            "failed_recharges": failed,
            "expected_rule": expected,
            "actual_action": action
        })


print("\nRule errors:", len(rule_errors))

if len(rule_errors) == 0:
    print("All retention offers follow the required policy rules.")
else:
    print("Rule validation failed.")
    print(rule_errors)