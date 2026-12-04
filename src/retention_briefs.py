import pandas as pd


# ---------------------------------------------------------
# 1. Load subscriber and retention data
# ---------------------------------------------------------

subscribers = pd.read_csv(
    "../data/clean/subscribers.csv"
)

retention_priority = pd.read_csv(
    "../outputs/retention_priority.csv"
)


print("Subscribers shape:", subscribers.shape)

print(
    "Retention priority shape:",
    retention_priority.shape
)


print("\nRetention priority preview:")

print(
    retention_priority.head()
)


# ---------------------------------------------------------
# 2. Join retention priority with subscriber details
# ---------------------------------------------------------

brief_data = retention_priority.merge(
    subscribers,
    on="subscriber_id",
    how="left"
)

print("\nBrief data shape:", brief_data.shape)

print("\nBrief data columns:")

print(
    brief_data.columns.tolist()
)


# ---------------------------------------------------------
# 3. Prepare customer information for retention briefs
# ---------------------------------------------------------

brief_columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "city",
    "plan_id",
    "tenure_months",
    "age",
    "payment_mode",
    "auto_renew",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

brief_data = brief_data[brief_columns]

print("\nSelected brief columns:")

print(
    brief_data.columns.tolist()
)

print("\nFirst customer:")

print(
    brief_data.iloc[0].to_dict()
)

# ---------------------------------------------------------
# 4. Generate retention brief
# ---------------------------------------------------------

def create_retention_brief(row):
    """
    Create a concise retention brief for one priority subscriber.
    """

    brief = f"""
Subscriber ID: {row['subscriber_id']}

Risk:
- Churn probability: {row['churn_probability']:.2%}
- Revenue at risk: INR {row['revenue_at_risk_inr']:.2f}
- Segment: {row['segment_name']}

Customer profile:
- City: {row['city']}
- Plan: {row['plan_id']}
- Tenure: {row['tenure_months']} months
- Monthly recharge: INR {row['monthly_recharge_inr']}
- Auto-renew: {row['auto_renew']}
- Payment mode: {row['payment_mode']}

Engagement:
- Hours watched per week: {row['hours_watched_per_week']}
- HD hours per week: {row['hd_hours_per_week']}
- Sports hours per week: {row['sports_hours_per_week']}
- Channels watched: {row['channels_watched']}
- Add-on count: {row['add_on_count']}

Support / cancellation signals:
- Support calls in last 90 days: {row['support_calls_90d']}
- Closure request logged: {row['closure_request_logged']}

Recommended retention action:
Contact the subscriber proactively and address the strongest available churn signal.
"""

    return brief.strip()


print("\nSample retention brief:")

print(
    create_retention_brief(
        brief_data.iloc[0]
    )
)