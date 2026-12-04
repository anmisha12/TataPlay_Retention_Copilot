import os
import pandas as pd
import re
import chromadb
import mock_llm

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)


# ---------------------------------------------------------
# 1. Chunk text
# ---------------------------------------------------------

def chunk_text(text, size=400, overlap=60):
    chunks = []

    start = 0

    while start + overlap < len(text):
        end = min(start + size, len(text))

        chunks.append(text[start:end])

        start += size - overlap

    return chunks


# ---------------------------------------------------------
# 2. Load and chunk policy files
# ---------------------------------------------------------

policy_folder = "../data/policies"

all_chunks = []

for filename in sorted(os.listdir(policy_folder)):

    if filename.endswith(".txt"):

        filepath = os.path.join(
            policy_folder,
            filename
        )

        with open(
            filepath,
            "r",
            encoding="utf-8"
        ) as file:

            text = file.read()

        chunks = chunk_text(text)

        print(
            filename,
            "->",
            len(chunks),
            "chunks"
        )

        for i, chunk in enumerate(chunks):

            all_chunks.append({
                "source": filename,
                "chunk": i,
                "text": chunk
            })


print("\nTotal chunks:", len(all_chunks))


# ---------------------------------------------------------
# 3. Create Chroma collection
# ---------------------------------------------------------

client = chromadb.Client()

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.create_collection(
    name="tata_play_policies",
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    },
    embedding_function=embedding_function
)


# ---------------------------------------------------------
# 4. Store policy chunks
# ---------------------------------------------------------

ids = []
documents = []
metadatas = []

for item in all_chunks:

    chunk_id = (
        item["source"]
        + "_"
        + str(item["chunk"])
    )

    ids.append(chunk_id)
    documents.append(item["text"])

    metadatas.append({
        "source": item["source"],
        "chunk": item["chunk"]
    })


collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas
)


print("\nChroma collection created successfully.")
print("Documents stored:", collection.count())


# ---------------------------------------------------------
# 5. Retrieval function
# ---------------------------------------------------------

def retrieve(query, k=3):
    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for i in range(len(results["documents"][0])):

        distance = results["distances"][0][i]

        retrieved.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - distance,
            "text": results["documents"][0][i]
        })

    return retrieved


# ---------------------------------------------------------
# 6. Retrieval test
# ---------------------------------------------------------

results = retrieve(
    "Can I get a refund for a failed recharge?",
    k=3
)

print("\nRetrieval test:")

for result in results:

    print("\nSource:", result["source"])

    print(
        "Similarity:",
        round(result["similarity"], 3)
    )

    print(
        "Text:",
        result["text"][:200]
    )


# ---------------------------------------------------------
# 7. Load evaluation questions
# ---------------------------------------------------------

eval_path = "../data/raw/policy_eval.csv"

eval_df = pd.read_csv(
    eval_path,
    keep_default_na=False
)

print("\nPolicy evaluation shape:", eval_df.shape)

print(
    "Columns:",
    eval_df.columns.tolist()
)


# ---------------------------------------------------------
# 8. Policy files
# ---------------------------------------------------------

policy_files = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt"
]


# ---------------------------------------------------------
# 9. Keyword baseline
# ---------------------------------------------------------

def keyword_baseline(question):

    question_words = set(
        re.findall(
            r"[a-z]+",
            question.lower()
        )
    )

    question_words = (
        question_words
        - set(mock_llm.STOP)
    )

    scores = {}

    for filename in policy_files:

        filepath = os.path.join(
            policy_folder,
            filename
        )

        with open(
            filepath,
            "r",
            encoding="utf-8"
        ) as file:

            policy_text = file.read()

        policy_words = set(
            re.findall(
                r"[a-z]+",
                policy_text.lower()
            )
        )

        policy_words = (
            policy_words
            - set(mock_llm.STOP)
        )

        scores[filename] = len(
            question_words & policy_words
        )

    best_score = max(scores.values())

    best_files = [
        filename
        for filename, score in scores.items()
        if score == best_score
    ]

    best_file = sorted(best_files)[0]

    return best_file, best_score


# ---------------------------------------------------------
# 10. Evaluate retrieval
# ---------------------------------------------------------

evaluation_results = []

for _, row in eval_df.iterrows():

    question = row["question"]

    expected_file = row["expected_file"]

    results = retrieve(
        question,
        k=3
    )

    top_files = [
        result["source"]
        for result in results
    ]

    top1_file = top_files[0]

    top1_similarity = results[0]["similarity"]

    if expected_file == "":

        top3_hit = False
        top1_hit = False

    else:

        top3_hit = expected_file in top_files

        top1_hit = (
            expected_file == top1_file
        )

    keyword_file, keyword_score = (
        keyword_baseline(question)
    )

    evaluation_results.append({
        "question": question,
        "expected_file": expected_file,
        "top1_file": top1_file,
        "top1_similarity": top1_similarity,
        "top3_hit": top3_hit,
        "top1_hit": top1_hit,
        "keyword_file": keyword_file,
        "keyword_score": keyword_score
    })


eval_results_df = pd.DataFrame(
    evaluation_results
)


# ---------------------------------------------------------
# 11. Evaluation results
# ---------------------------------------------------------

print("\nRAG EVALUATION RESULTS")

answerable_df = eval_results_df[
    eval_results_df["expected_file"] != ""
]

unanswerable_df = eval_results_df[
    eval_results_df["expected_file"] == ""
]


print(
    "Answerable questions:",
    len(answerable_df)
)

print(
    "Unanswerable questions:",
    len(unanswerable_df)
)


print(
    "Top-3 file hits:",
    answerable_df["top3_hit"].sum(),
    "/",
    len(answerable_df)
)


print(
    "Top-1 file hits:",
    answerable_df["top1_hit"].sum(),
    "/",
    len(answerable_df)
)


print(
    "\nAnswerable top-1 similarity range:",
    round(
        answerable_df["top1_similarity"].min(),
        3
    ),
    "to",
    round(
        answerable_df["top1_similarity"].max(),
        3
    )
)


print(
    "Answerable top-1 similarity mean:",
    round(
        answerable_df["top1_similarity"].mean(),
        3
    )
)


print(
    "\nUnanswerable top-1 similarities:"
)

print(
    [
        round(value, 3)
        for value in
        unanswerable_df["top1_similarity"].tolist()
    ]
)


keyword_correct = (
    answerable_df["keyword_file"]
    == answerable_df["expected_file"]
).sum()


print(
    "\nKeyword baseline top-1 correct:",
    keyword_correct,
    "/",
    len(answerable_df)
)


print("\nDetailed evaluation:")

print(
    eval_results_df[
        [
            "question",
            "expected_file",
            "top1_file",
            "top1_similarity",
            "top3_hit",
            "top1_hit",
            "keyword_file",
            "keyword_score"
        ]
    ].to_string(index=False)
)


# ---------------------------------------------------------
# 12. Rejection threshold
# ---------------------------------------------------------

REJECTION_THRESHOLD = 0.32


def answer(question):
    results = retrieve(
        question,
        k=3
    )

    best_result = results[0]

    if best_result["similarity"] < REJECTION_THRESHOLD:

        return "I don't have enough information to answer that"

    return best_result["text"]


# ---------------------------------------------------------
# 13. Answer tests
# ---------------------------------------------------------

print("\nAnswer test 1:")

print(
    answer(
        "What is the fee for not returning the set top box?"
    )
)


print("\nAnswer test 2:")

print(
    answer(
        "Who won the cricket world cup final?"
    )
)


# ---------------------------------------------------------
# 14. Chunk-size comparison
# ---------------------------------------------------------

for chunk_size in [300, 400, 500]:

    test_chunks = []

    for filename in sorted(os.listdir(policy_folder)):

        if filename.endswith(".txt"):

            filepath = os.path.join(
                policy_folder,
                filename
            )

            with open(
                filepath,
                "r",
                encoding="utf-8"
            ) as file:

                text = file.read()

            chunks = chunk_text(
                text,
                size=chunk_size,
                overlap=60
            )

            test_chunks.extend(chunks)

    print(
        f"Chunk size {chunk_size}: "
        f"{len(test_chunks)} chunks"
    )


# ---------------------------------------------------------
# 15. Save RAG evaluation results
# ---------------------------------------------------------

output_path = "../outputs/rag_eval.csv"

eval_results_df.to_csv(
    output_path,
    index=False
)

print("\nSaved RAG evaluation:")
print(output_path)