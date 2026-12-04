import os
import time
import requests
import mock_llm


BASE_DELAY = 0.05


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Call the configured language model endpoint with retries for rate limits.

    In mock mode, the supplied offline mock_llm is used.
    In live mode, requests.post is used with credentials from environment
    variables.
    """

    mode = os.getenv("LLM_MODE", "mock")

    if mode == "live":

        url = os.getenv("LLM_URL")
        api_key = os.getenv("LLM_API_KEY")

        if not url:
            raise RuntimeError("LLM_URL is not configured.")

        if not api_key:
            raise RuntimeError("LLM_API_KEY is not configured.")

        post_function = requests.post

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    else:

        url = mock_llm.URL
        post_function = mock_llm.post

        headers = {
            "Authorization": "Bearer test",
            "Content-Type": "application/json"
        }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for retry_number in range(4):

        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:

            response_json = response.json()

            finish_reason = (
                response_json
                .get("choices", [{}])[0]
                .get("finish_reason")
            )

            if finish_reason == "length":
                print("Note: finish_reason is 'length'.")

            return response_json["choices"][0]["message"]["content"]

        if response.status_code == 429:

            if retry_number == 3:
                raise RuntimeError(
                    "LLM request failed after 3 retries due to rate limiting."
                )

            wait_time = BASE_DELAY * (2 ** retry_number)

            time.sleep(wait_time)

            continue

        if response.status_code in {400, 401, 404}:
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}."
            )

        raise RuntimeError(
            f"LLM request failed with unexpected HTTP status "
            f"{response.status_code}."
        )