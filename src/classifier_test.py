import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


def run_classifier(prompt_text, ticket_text):
    prompt = ChatPromptTemplate.from_messages([
        ("system", prompt_text),
        ("human", "{ticket}")
    ])

    def call_model(prompt_value):
        messages = prompt_value.to_messages()

        message_dicts = []

        for message in messages:
            message_dicts.append({
                "role": "system" if message.type == "system" else "user",
                "content": message.content
            })

        return call_llm(message_dicts)

    chain = prompt | call_model | StrOutputParser()

    return chain.invoke({
        "ticket": ticket_text
    }).strip()


# --------------------------------------------------
# Read tickets
# --------------------------------------------------

tickets = pd.read_csv("../data/raw/tickets.csv")

print("Tickets shape:", tickets.shape)

# Remove unreadable "..." tickets
readable_tickets = tickets[tickets["text"].astype(str).str.strip() != "..."].copy()

print("Readable tickets:", len(readable_tickets))


# --------------------------------------------------
# Strong zero-shot prompt
# --------------------------------------------------

zero_shot_prompt = """
TICKET CLASSIFIER

You are an expert customer-support ticket classifier for Tata Play.

Your task is to classify each customer support ticket into exactly ONE
of these four categories:

billing
signal
plan_change
cancellation

Choose the category that best matches the customer's main issue.

Return ONLY the label.
Do not provide an explanation.
Do not create or use any new labels.
"""

# --------------------------------------------------
# Few-shot prompt
# --------------------------------------------------

examples = pd.read_csv("../data/raw/few_shot_examples.csv")

few_shot_text = ""

for _, row in examples.iterrows():
    few_shot_text += f"Ticket: {row['text']}\n"
    few_shot_text += f"Label: {row['label']}\n\n"


few_shot_prompt = f"""
TICKET CLASSIFIER

You are a customer-support ticket classifier.

Classify the ticket into exactly ONE of these four labels:
billing
signal
plan_change
cancellation

Return ONLY the label.
Do not explain your answer.
Do not create any new labels.

Here are examples:

{few_shot_text}
"""


# --------------------------------------------------
# Zero-shot classification
# --------------------------------------------------

print("\nRunning zero-shot classification...")

mock_llm.reset()

zero_shot_results = []

for i, row in readable_tickets.iterrows():
    result = run_classifier(
        zero_shot_prompt,
        row["text"]
    )

    zero_shot_results.append(result)

print("Zero-shot classification completed.")


# --------------------------------------------------
# Few-shot classification
# --------------------------------------------------

print("\nRunning few-shot classification...")

mock_llm.reset()

few_shot_results = []

for i, row in readable_tickets.iterrows():
    result = run_classifier(
        few_shot_prompt,
        row["text"]
    )

    few_shot_results.append(result)

print("Few-shot classification completed.")


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_predictions(predictions, true_labels, name):
    valid_count = sum(
        prediction in VALID_LABELS
        for prediction in predictions
    )

    correct_count = sum(
        prediction == true_label
        for prediction, true_label in zip(
            predictions,
            true_labels
        )
    )

    accuracy = correct_count / len(true_labels)

    print(f"\n{name}")
    print("Valid labels:", valid_count, "/", len(true_labels))
    print("Correct:", correct_count, "/", len(true_labels))
    print("Accuracy:", round(accuracy * 100, 2), "%")


true_labels = readable_tickets["true_category"].tolist()

evaluate_predictions(
    zero_shot_results,
    true_labels,
    "ZERO-SHOT RESULTS"
)

evaluate_predictions(
    few_shot_results,
    true_labels,
    "FEW-SHOT RESULTS"
)


# --------------------------------------------------
# Save classification results
# --------------------------------------------------

output = readable_tickets[
    ["ticket_id", "true_category"]
].copy()

output["zero_shot"] = zero_shot_results
output["few_shot"] = few_shot_results

output.to_csv(
    "../outputs/ticket_classification.csv",
    index=False
)

print("\nSaved:")
print("../outputs/ticket_classification.csv")


# --------------------------------------------------
# Show few-shot mistakes
# --------------------------------------------------

wrong_few_shot = output[
    output["few_shot"] != output["true_category"]
]

print("\nFew-shot wrong tickets:")
print(
    wrong_few_shot[
        ["ticket_id", "true_category", "few_shot"]
    ].to_string(index=False)
)

print("\nNumber of few-shot mistakes:", len(wrong_few_shot))

