
import sys
sys.path.append("..")

import pandas as pd
import mock_llm
import json
import time


print("mock_llm loaded successfully")


# ============================================================
# LOAD TICKETS
# ============================================================

tickets = pd.read_csv("../data/raw/tickets.csv")

print("Tickets shape:", tickets.shape)
print(tickets.head())

print("\nTicket columns:")
print(tickets.columns.tolist())


# ============================================================
# VALID VALUES
# ============================================================

allowed_categories = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}

required_fields = {
    "subscriber_id",
    "category",
    "urgency",
    "wants_refund"
}


# ============================================================
# SEND REQUEST
# ============================================================

def send_request(messages):

    while True:

        response = mock_llm.post(
            mock_llm.URL,
            headers={"Authorization": "Bearer test"},
            json={
                "model": "mock-model",
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 300
            }
        )

        # Every 9th call can be rate limited.
        # Immediate retry should succeed.
        if response.status_code == 429:
            time.sleep(0.1)
            continue

        return response


# ============================================================
# FIRST EXTRACTION
# ============================================================

def extract_ticket(ticket_text):

    messages = [
        {
            "role": "system",
            "content": (
                "TICKET EXTRACTOR\n"
                "Extract the ticket into JSON with exactly these fields: "
                "subscriber_id, category, urgency, wants_refund."
            )
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    return send_request(messages)


# ============================================================
# PARSE RESPONSE
# ============================================================

def parse_response(response):

    if response.status_code != 200:
        return None, "rate_limit"

    try:

        content = response.json()["choices"][0]["message"]["content"]

        data = json.loads(content)

    except Exception:

        return None, "invalid_json"

    # Exact fields
    if set(data.keys()) != required_fields:
        return None, "schema_violation"

    # Valid category
    if data["category"] not in allowed_categories:
        return None, "schema_violation"

    # Valid urgency
    if not isinstance(data["urgency"], int):
        return None, "schema_violation"

    if not 1 <= data["urgency"] <= 5:
        return None, "schema_violation"

    # Valid refund flag
    if not isinstance(data["wants_refund"], bool):
        return None, "schema_violation"

    return data, "valid"


# ============================================================
# PROCESS ALL 150 TICKETS
# ============================================================

results = []

for _, row in tickets.iterrows():

    ticket_text = row["text"]


    # --------------------------------------------------------
    # FIRST ATTEMPT
    # --------------------------------------------------------

    response = extract_ticket(ticket_text)

    data, status = parse_response(response)


    # --------------------------------------------------------
    # ONE VALIDATION RETRY
    # IMPORTANT:
    # Original ticket and VALIDATION ERROR are separate
    # user messages.
    # --------------------------------------------------------

    if status in ["invalid_json", "schema_violation"]:

        validation_messages = [
            {
                "role": "system",
                "content": (
                    "TICKET EXTRACTOR\n"
                    "Extract the ticket into JSON with exactly these fields: "
                    "subscriber_id, category, urgency, wants_refund."
                )
            },
            {
                "role": "user",
                "content": ticket_text
            },
            {
                "role": "user",
                "content": (
                    "VALIDATION ERROR\n"
                    "Return ONLY valid JSON with exactly these fields: "
                    "subscriber_id, category, urgency, wants_refund. "
                    "category must be one of: "
                    "billing, signal, plan_change, cancellation. "
                    "urgency must be an integer from 1 to 5. "
                    "wants_refund must be true or false."
                )
            }
        ]

        response = send_request(validation_messages)

        data, status = parse_response(response)


    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    if data is None:

        results.append({
            "ticket_id": row["ticket_id"],
            "subscriber_id": None,
            "category": None,
            "urgency": None,
            "wants_refund": None,
            "status": "manual_review"
        })

    else:

        results.append({
            "ticket_id": row["ticket_id"],
            "subscriber_id": data["subscriber_id"],
            "category": data["category"],
            "urgency": data["urgency"],
            "wants_refund": data["wants_refund"],
            "status": "valid"
        })


# ============================================================
# RESULTS
# ============================================================

print("\nExtraction completed.")

print("Total tickets:", len(results))

print(
    "Valid tickets:",
    sum(r["status"] == "valid" for r in results)
)

print(
    "Manual review:",
    sum(r["status"] == "manual_review" for r in results)
)


# ============================================================
# MANUAL REVIEW TICKETS
# ============================================================

print("\nManual review tickets:")

for r in results:

    if r["status"] == "manual_review":
        print(r)
# ============================================================
# SAVE EXTRACTION RESULTS
# ============================================================

import os

os.makedirs("../outputs", exist_ok=True)

with open("../outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:

    for r in results:
        f.write(json.dumps(r) + "\n")

print("\nSaved: ../outputs/ticket_extractions.jsonl")