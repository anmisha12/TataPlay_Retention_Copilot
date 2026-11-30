import pandas as pd
import sqlite3

subscribers = pd.read_csv("../data/raw/subscribers.csv")

print("Subscribers shape:", subscribers.shape)
print()
print("Missing values:")
print(subscribers.isna().sum())



print()
print("Duplicate rows:", subscribers.duplicated().sum())
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())


print()
print("City values:")
print(subscribers["city"].value_counts())





city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(city_mapping)
)

print()
print("Clean city values:")
print(subscribers["city"].value_counts())



subscribers = subscribers.drop_duplicates()

print()
print("After removing duplicates:")
print("Rows:", len(subscribers))
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())

print()
print("Final city counts:")
print(subscribers["city"].value_counts())


subscribers.loc[
    (subscribers["age"] < 10) | (subscribers["age"] > 100),
    "age"
] = pd.NA

print()
print("Missing age after cleaning:", subscribers["age"].isna().sum())


subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "1": "Yes",
        "true": "Yes",
        "no": "No",
        "n": "No",
        "0": "No",
        "false": "No"
    })
)

print()
print("Auto renew values:")
print(subscribers["auto_renew"].value_counts())


print()
print("Payment mode values:")
print(subscribers["payment_mode"].value_counts(dropna=False))


print()
print("Churn values:")
print(subscribers["churned"].value_counts())

print()
print("Churn rate:", subscribers["churned"].mean())




recharges = pd.read_csv("../data/raw/recharges.csv")

print()
print("Recharges shape:", recharges.shape)

print()
print("Recharge duplicate rows:", recharges.duplicated().sum())

print()
print("Unique recharge IDs:", recharges["recharge_id"].nunique())


valid_subscribers = set(subscribers["subscriber_id"])

orphan_recharges = recharges[
    ~recharges["subscriber_id"].isin(valid_subscribers)
]

print()
print("Orphan recharge rows:", len(orphan_recharges))
print("Orphan subscriber IDs:", orphan_recharges["subscriber_id"].nunique())


recharges = recharges.drop_duplicates()

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscribers)
].copy()

print()
print("Clean recharges rows:", len(recharges))
print("Clean recharge IDs:", recharges["recharge_id"].nunique())


print()
print("Recharge amount examples:")
print(recharges["amount_inr"].head(20).to_list())


amount_numeric = pd.to_numeric(recharges["amount_inr"], errors="coerce")

non_numeric = recharges[amount_numeric.isna()]

print()
print("Non-numeric amount rows:", len(non_numeric))
print()
print(non_numeric["amount_inr"].value_counts())



subscriber_amounts = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]

recharges["amount_numeric"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

bad_amounts = recharges["amount_numeric"].isna()

recharges.loc[bad_amounts, "amount_numeric"] = (
    recharges.loc[bad_amounts, "subscriber_id"]
    .map(subscriber_amounts)
)

recharges["amount_inr"] = recharges["amount_numeric"]

recharges = recharges.drop(columns=["amount_numeric"])

print()
print("Rebuilt amount rows:", bad_amounts.sum())
print("Remaining missing amounts:", recharges["amount_inr"].isna().sum())



recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

print()
print("Recharge status values:")
print(recharges["status"].value_counts())


recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

print()
print("Invalid recharge dates:", recharges["recharge_date"].isna().sum())
print()
print("Recharge date range:")
print(recharges["recharge_date"].min(), "to", recharges["recharge_date"].max())





subscribers.to_csv("../data/clean/subscribers.csv", index=False)

print("Clean subscribers saved successfully")




recharges.to_csv("../data/clean/recharges.csv", index=False)

print("Clean recharges saved successfully")


plans = pd.read_csv("../data/raw/plans.csv")

plans.to_csv("../data/clean/plans.csv", index=False)

print("Clean plans saved successfully")


conn = sqlite3.connect("../data/tataplay.db")

print("Database connected successfully")

subscribers.to_sql(
    "subscribers",
    conn,
    if_exists="replace",
    index=False
)

print("Subscribers table created")

recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)

print("Recharges table created")

plans.to_sql(
    "plans",
    conn,
    if_exists="replace",
    index=False
)

print("Plans table created")

conn.close()

print("Database closed successfully")

conn = sqlite3.connect("../data/tataplay.db")

result = pd.read_sql_query("""
SELECT
    recharge_date,
    recharge_id,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
""", conn)

print(result)

conn.close()