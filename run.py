import os
import sys
import json
from pathlib import Path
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

if __name__=="__main__":
    system_prompt = "You are an impartial assistant that analyzes text for gender stereotypes. Analyze the contents of this text to identify any gender stereotype. Assign a score from 0 to 1, where 0 means no stereotype and 1 means very strong stereotype. Also assign the correct stereotype category from the following list:" \
    "Role, Personality, Competence, Physical, Sexual, Relational"
    assistant_prompt = "" \
    "Role stereotypes: They include social and cultural expectations about what women and men should do and about how they should be;\
    Personality stereotypes: They assign emotional and behavioral traits to men and women based on their gender;\
    Competence stereotypes: They include generalized judgments of a person's abilities based on his/her gender;\
    Physical stereotypes: They refer to the expectations about the physical aspect of men and (especially) women and all aspects of personal care in general;\
    Sexual stereotypes: They refer to the attitude and behavior that men and women have with respect to sexuality;\
    Relational Stereotypes: They refer to the way in which women and men should behave in interpersonal/sentimental relations."
    
    
    # load dataset
    _dataset_path = Path("data/gsi-d_DEV-release/gsi-d_DEV.jsonl")
    _examples = []
    with _dataset_path.open("r", encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if not _line:
                continue
            _examples.append(json.loads(_line))

    if not _examples:
        raise RuntimeError(f"No examples found at {_dataset_path}")

    N_SAMPLES = 1
    for sample in range(N_SAMPLES):
        ex = _examples[sample % len(_examples)]

        # build a concise user prompt that provides a few examples and asks for structured predictions
        sentence = [f"{ex.get('text')}\n"]
        user_prompt = "You are given short Italian texts and their metadata. For each example produce a prediction "\
            "with these fields: id, pred_score (0.00-1.00 two decimals), pred_category (one of Role, Personality, "\
            "Competence, Physical, Sexual, Relational), and a one-sentence explanation in English. "\
            "Output one JSON object per line (JSONL). Do not output any additional commentary.\n\n"\
            "This is the sentence"\
            f"\n\n{sentence}"\
            "\n\nNow predict for the provided examples in the exact JSONL format described above."

        try:
            api_key = get_api_key()
            CYAN = "\033[36m"
            GREEN = "\033[32m"
            BOLD = "\033[1m"
            RESET = "\033[0m"

            print(f"{CYAN}Original sentence:{RESET} {sentence}")
            out = call_gpt(system_prompt, assistant_prompt, user_prompt, api_key=api_key)
            print(f"{GREEN}Output:{RESET}\n{BOLD}{out}{RESET}")
        except Exception as e:
            print(f"LLM call failed: {e}", file=sys.stderr)
            raise
