import os
from openai import OpenAI

def get_api_key() -> str:
    key = os.getenv("API_KEY")
    if not key:
        raise EnvironmentError("Missing required environment variable: API_KEY")
    return key

def call_gpt(system_prompt: str, assistant_prompt: str, user_prompt: str, model: str = "gpt-5", api_key: str | None = None) -> str:
    """
    Call a Chat Completions API using the OpenAI client and return the assistant reply as a string.
    Accepts an explicit api_key or falls back to get_api_key().
    """

    if api_key is None:
        api_key = get_api_key()

    client = OpenAI(api_key=api_key)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "assistant", "content": assistant_prompt},
        {"role": "user", "content": user_prompt},
    ]

    completion_args = {
        "model": model,
        "messages": messages
    }

    if not model.startswith("gpt-5"):
        completion_args["temperature"] = 0.6

    try:
        completion = client.chat.completions.create(**completion_args)
    except Exception as e:
        raise RuntimeError(f"API request failed: {e}")

    try:
        return completion.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"Unexpected API response format: {e}")
