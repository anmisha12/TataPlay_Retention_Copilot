import os
import json
import pandas as pd


print("=" * 60)
print("PART D FINAL CHECK")
print("=" * 60)


# ---------------------------------------------------------
# 1. Check required files
# ---------------------------------------------------------

required_files = [
    "../outputs/ticket_classification.csv",
    "../outputs/ticket_extractions.jsonl",
    "../outputs/rag_eval.csv",
    "../outputs/retention_briefs.jsonl"
]

print("\nRequired output files:")

for file_path in required_files:
    exists = os.path.exists(file_path)

    print(
        file_path,
        "->",
        "FOUND" if exists else "MISSING"
    )


# ---------------------------------------------------------
# 2. Ticket classification
# ---------------------------------------------------------

classification = pd.read_csv(
    "../outputs/ticket_classification.csv"
)

print("\nTicket classification:")
print("Rows:", len(classification))
print("Columns:", list(classification.columns))


# ---------------------------------------------------------
# 3. Ticket extraction
# ---------------------------------------------------------

extractions = []

with open(
    "../outputs/ticket_extractions.jsonl",
    "r",
    encoding="utf-8"
) as file:

    for line in file:
        extractions.append(json.loads(line))

print("\nTicket extractions:")
print("Rows:", len(extractions))

status_counts = {}

for item in extractions:
    status = item["status"]
    status_counts[status] = status_counts.get(status, 0) + 1

print("Status counts:", status_counts)


# ---------------------------------------------------------
# 4. RAG evaluation
# ---------------------------------------------------------

rag_eval = pd.read_csv(
    "../outputs/rag_eval.csv",
    keep_default_na=False
)

print("\nRAG evaluation:")
print("Rows:", len(rag_eval))
print("Columns:", list(rag_eval.columns))

print(
    "Top-1 correct:",
    int(rag_eval["top1_hit"].sum()),
    "/",
    len(rag_eval)
)


# ---------------------------------------------------------
# 5. Retention briefs
# ---------------------------------------------------------

briefs = []

with open(
    "../outputs/retention_briefs.jsonl",
    "r",
    encoding="utf-8"
) as file:

    for line in file:
        briefs.append(json.loads(line))

print("\nRetention briefs:")
print("Rows:", len(briefs))

risk_counts = {}

for item in briefs:
    risk = item["brief"]["risk_band"]

    risk_counts[risk] = (
        risk_counts.get(risk, 0) + 1
    )

print("Risk counts:", risk_counts)


# ---------------------------------------------------------
# 6. Final result
# ---------------------------------------------------------

all_checks_pass = (
    len(classification) == 146
    and len(extractions) == 150
    and len(rag_eval) == 16
    and len(briefs) == 15
)

print("\n" + "=" * 60)

if all_checks_pass:
    print("PART D FINAL CHECK: PASSED")
else:
    print("PART D FINAL CHECK: REVIEW NEEDED")

print("=" * 60)