import os
import mock_llm

from llm_client import call_llm


# ---------------------------------------------------------
# 1. Normal successful call
# ---------------------------------------------------------

print("=" * 60)
print("TEST 1: Normal successful call")
print("=" * 60)

mock_llm.reset()

messages = [
    {
        "role": "user",
        "content": "Say hello in one short sentence."
    }
]

result = call_llm(
    messages,
    temperature=0.0,
    max_tokens=300
)

print("Result:", result)


# ---------------------------------------------------------
# 2. max_tokens=3 should show finish_reason=length
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TEST 2: max_tokens=3")
print("=" * 60)

mock_llm.reset()

result = call_llm(
    messages,
    temperature=0.0,
    max_tokens=3
)

print("Result:", result)


# ---------------------------------------------------------
# 3. Missing Authorization header -> 401
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TEST 3: Missing Authorization")
print("=" * 60)

mock_llm.reset()

try:
    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Content-Type": "application/json"
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 300
        }
    )

    print("HTTP status:", response.status_code)

except Exception as error:
    print("Error:", error)


# ---------------------------------------------------------
# 4. Wrong URL -> 404
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TEST 4: Wrong URL")
print("=" * 60)

mock_llm.reset()

try:
    response = mock_llm.post(
        "https://wrong-url.example.com",
        headers={
            "Authorization": "Bearer test",
            "Content-Type": "application/json"
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 300
        }
    )

    print("HTTP status:", response.status_code)

except Exception as error:
    print("Error:", error)


# ---------------------------------------------------------
# 5. Memory test
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TEST 5: Memory test")
print("=" * 60)

mock_llm.reset()

memory_messages = [
    {
        "role": "user",
        "content": "My favorite color is purple."
    },
    {
        "role": "assistant",
        "content": "Got it."
    },
    {
        "role": "user",
        "content": "What is my favorite color?"
    }
]

result = call_llm(
    memory_messages,
    temperature=0.0,
    max_tokens=300
)

print("Result:", result)


# ---------------------------------------------------------
# 6. Thirty calls: exactly 3 rate limits recovered
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TEST 6: Thirty calls with rate limits")
print("=" * 60)

mock_llm.reset()

success_count = 0

for i in range(30):

    result = call_llm(
        [
            {
                "role": "user",
                "content": f"Test call number {i + 1}"
            }
        ],
        temperature=0.0,
        max_tokens=300
    )

    success_count += 1

print("Successful calls:", success_count)
print("Total mock POST calls:", mock_llm._state["calls"])

expected_calls = 33

print(
    "Exactly 3 rate limits recovered:",
    mock_llm._state["calls"] == expected_calls
)