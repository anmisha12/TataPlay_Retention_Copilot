import json
import pandas as pd

from typing import Optional, Literal

from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from llm_client import call_llm


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)


def call_model(prompt_value):
    messages = prompt_value.to_messages()

    message_dicts = []

    for message in messages:
        message_dicts.append({
            "role": "system" if message.type == "system" else "user",
            "content": message.content
        })

    return call_llm(message_dicts)


system_prompt = """TICKET EXTRACTOR

Extract the required fields from the customer support ticket.

Return ONLY valid JSON matching the required schema.

{format_instructions}
"""


prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{ticket_text}")
]).partial(
    format_instructions=parser.get_format_instructions()
)


chain = prompt | call_model | parser


print("Pydantic extraction chain created successfully.")

# Process all 150 tickets

tickets = pd.read_csv("../data/raw/tickets.csv")

mock_llm.reset()

results = []

for index, row in tickets.iterrows():

    ticket_id = row["ticket_id"]
    ticket_text = row["text"]

    status = "valid"
    attempts = 0
    record = None

    messages = None

    for attempt in range(3):

        attempts += 1

        try:
            if attempt == 0:
                result = chain.invoke({
                    "ticket_text": ticket_text
                })
            else:
                result = call_llm(messages)

                result = parser.parse(result)

            record = result
            break

        except Exception as e:

            if attempt == 2:
                status = "manual_review"
                record = None
                break

            if messages is None:
                messages = [
                    {
                        "role": "system",
                        "content": system_prompt.format(
                            format_instructions=parser.get_format_instructions()
                        )
                    },
                    {
                        "role": "user",
                        "content": ticket_text
                    }
                ]

            bad_reply = str(e)

            messages.append({
                "role": "assistant",
                "content": bad_reply
            })

            messages.append({
                "role": "user",
                "content": "VALIDATION ERROR: " + str(e)
            })

    results.append({
        "ticket_id": ticket_id,
        "status": status,
        "attempts": attempts,
        "record": record.model_dump() if record else None
    })


with open("../outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as file:

    for item in results:
        file.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )


print("\nExtraction completed.")
print("Total tickets:", len(results))
print(
    "Valid:",
    sum(1 for r in results if r["status"] == "valid")
)
print(
    "Manual review:",
    sum(1 for r in results if r["status"] == "manual_review")
)

print("\nSaved:")
print("../outputs/ticket_extractions.jsonl")
from collections import Counter

attempt_counts = Counter(r["attempts"] for r in results)

print("\nAttempt counts:")

for attempts, count in sorted(attempt_counts.items()):
    print(
        f"{attempts} attempt(s): {count} ticket(s)"
    )

    print("\n--- EXTRACTION VERIFICATION ---")

    # Count valid records
    valid_records = [
        r for r in results
        if r["status"] == "valid"
    ]

    print("Valid records:", len(valid_records))

    # Count wants_refund=True
    refund_count = sum(
        1
        for r in valid_records
        if r["record"]["wants_refund"] is True
    )

    print("wants_refund=True:", refund_count)

    # Count missing subscriber IDs
    missing_subscriber_count = sum(
        1
        for r in valid_records
        if r["record"]["subscriber_id"] is None
    )

    print(
        "subscriber_id is null:",
        missing_subscriber_count
    )

    # Manual review IDs
    manual_review_ids = [
        r["ticket_id"]
        for r in results
        if r["status"] == "manual_review"
    ]

    print(
        "Manual review IDs:",
        manual_review_ids
    )