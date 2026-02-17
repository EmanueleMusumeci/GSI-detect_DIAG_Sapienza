import os
import torch
from openai import OpenAI

def get_device(requested_device: str = "cuda") -> str:
    """
    Get the available device. If 'cuda' is requested but fails to initialize,
    fallback to 'cpu' with a warning.
    """
    if requested_device == "cuda":
        try:
            if torch.cuda.is_available():
                return "cuda"
            else:
                print("\033[93mWARNING: CUDA requested but not available. Falling back to CPU.\033[0m")
                return "cpu"
        except Exception as e:
            print(f"\033[93mWARNING: CUDA initialization failed ({e}). Falling back to CPU.\033[0m")
            return "cpu"
    
    return requested_device


def get_api_key() -> str:
    key = os.getenv("API_KEY")
    if not key:
        raise EnvironmentError("Missing required environment variable: API_KEY")
    return key

def call_gpt(system_prompt: str, assistant_prompt: str, user_prompt: str, few_shot_examples: list = None, model: str = "gpt-5", api_key: str | None = None) -> str:
    """
    Call a Chat Completions API using the OpenAI client and return the assistant reply as a string.
    Accepts an explicit api_key or falls back to get_api_key().
    Supports few-shot examples as a list of message dicts.
    """

    if api_key is None:
        api_key = get_api_key()

    client = OpenAI(api_key=api_key)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "assistant", "content": assistant_prompt}
    ]
    
    # Add few-shot examples if provided
    if few_shot_examples:
        messages += few_shot_examples
    
    messages += [
        {"role": "user", "content": user_prompt}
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
