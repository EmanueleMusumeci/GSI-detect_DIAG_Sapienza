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

def construct_dataset():
    system_prompt = (
        "You are an expert linguist specializing in detecting and classifying gender stereotypes in Italian texts. "
        "Your task is to augment a dataset by generating new realistic Italian texts that contain gender stereotypes with the SAME stereotype score and category as the original. "
        "The generated text must:\n"
        "1. Be natural, grammatically correct Italian\n"
        "2. Preserve the stereotype intensity level (score) of the original\n"
        "3. Use different wording and context while maintaining the stereotype category\n"
        "4. Sound authentic and plausible\n\n"
        "Stereotype definitions:\n"
        "- Role: expectations about what men/women should do, professions, or social responsibilities\n"
        "- Personality: emotional traits, behaviors, or attitudes stereotypically assigned by gender\n"
        "- Competence: assumptions about abilities, intelligence, or skills based on gender\n"
        "- Physical: stereotypes about appearance, beauty standards, grooming, or body image\n"
        "- Sexual: stereotypes about sexuality, sexual behavior, or sexualized language\n"
        "- Relational: expectations about romantic relationships, family roles, or social interactions\n\n"
        "Score intensity: 0.00=no stereotype, 0.25=mild, 0.50=moderate, 0.75=strong, 1.00=explicit/severe"
    )

    assistant_prompt = """A stereotype is defined as a pre-constituted, generalised and simplistic opinion — i.e., not based on personal evaluation of individual cases but mechanically repeated — about people or events and situations. Gender stereotypes, in particular, are often found in misogynistic hate speech but they also appear in non-hateful communication; unconscious stereotypes can be used with positive meaning as well.

Role stereotypes: social and cultural expectations about what women and men should do and how they should be.
Personality stereotypes: emotional and behavioral traits attributed to men and women based on their gender.
Competence stereotypes: generalized judgments of a person's abilities based on their gender.
Physical stereotypes: expectations about appearance, attractiveness, age, grooming, or body-related judgments.
Sexual stereotypes: attitudes and moral judgments about sexuality or sexual behavior; includes sexualized insults.
Relational stereotypes: expectations about how men and women should behave in interpersonal or sentimental relationships.
"""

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

    _output_path = Path("data/gsi-d_DEV-release/gsi-d_DEV_aug.jsonl")
    _output_path.parent.mkdir(parents=True, exist_ok=True)

    with _output_path.open("w", encoding="utf-8") as _out_file:
        for ex in _examples:
            id = ex.get("id")
            text = f"{ex.get('text')}"
            context_flag = f"{ex.get('context')}"
            gs_value = f"{ex.get('gs_value')}"
            gs_category = f"{ex.get('gs_category')}"
            
            text_parsed = text
            context = ""
            if context_flag == "with_context":
                context = text.split("]")[0][1:]
                text_parsed = text.split("]")[1].strip()

            user_prompt = (
                "Generate a NEW Italian text that contains the SAME gender stereotype as the original.\n\n"
                "IMPORTANT CONSTRAINTS:\n"
                "- Create a completely different sentence (different words, structure, and scenario)\n"
                "- Preserve the exact stereotype category and intensity score\n"
                "- Output ONLY a valid JSON object with NO additional text\n\n"
                "Original text:\n"
                f"{text_parsed}\n"
                "Stereotype category:\n"
                f"{gs_category}\n"
                "Stereotype intensity (0.00-1.00):\n"
                f"{gs_value}\n"
            )
            
            if context_flag == "with_context":
                user_prompt += (
                    "Context (for interpretation only):\n"
                    f"{context}\n"
                )
            
            user_prompt += (
                "\nRespond with ONLY this JSON structure:\n"
                "{\n"
                '  "text": "new Italian sentence here",\n'
                '  "gs_value": same score as original,\n'
                '  "gs_category": same category as original\n'
                "}"
            )

            if True:
                try:
                    api_key = get_api_key()
                    CYAN = "\033[36m"
                    GREEN = "\033[32m"
                    MAGENTA = "\033[35m"
                    BOLD = "\033[1m"
                    RESET = "\033[0m"

                    print(f"{CYAN}Original text:{RESET} {text}")
                    print(f"{MAGENTA}Context flag:{RESET} {context_flag}")
                    out = call_gpt(system_prompt, assistant_prompt, user_prompt, api_key=api_key)

                    try:
                        out_json = json.loads(out)
                        out_json["text"] = out_json.pop("text")
                        out_json["gs_value"] = out_json.pop("gs_value")
                        out_json["gs_category"] = out_json.pop("gs_category").lower()
                        out = json.dumps(out_json, ensure_ascii=False, indent=2)
                        
                        # write to output file
                        _out_file.write(json.dumps(out_json, ensure_ascii=False) + "\n")
                        _out_file.flush()
                    except Exception as e:
                        print(f"Failed to parse or augment output: {e}", file=sys.stderr)

                    print(f"{GREEN}Output:{RESET}\n{BOLD}{out}{RESET}")
                
                except Exception as e:
                    print(f"LLM call failed: {e}", file=sys.stderr)
                    raise


if __name__=="__main__":
    construct_dataset()
        