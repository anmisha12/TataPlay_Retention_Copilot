import mock_llm
from llm_client import call_llm


print("TEST 1: Normal request")

mock_llm.reset()

messages = [
    {
        "role": "user",
        "content": "Hello"
    }
]

answer = call_llm(messages)

print("Response:", answer)


print("\nTEST 2: max_tokens=3")

mock_llm.reset()

answer = call_llm(
    messages,
    max_tokens=3
)

print("Response:", answer)