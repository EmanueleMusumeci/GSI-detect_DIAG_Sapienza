import os
import sys
import json
from pathlib import Path

from tqdm import tqdm
from openai import OpenAI
from sklearn.metrics import mean_squared_error
from sklearn.metrics import f1_score
import random
import lancedb
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector
import pandas as pd

func = get_registry().get("sentence-transformers").create()

class MySchema(LanceModel):
    # Embed the 'text' field automatically
    text: str = func.SourceField()
    # Store the embeddings in the 'vector' field
    vector: Vector(func.ndims()) = func.VectorField()


def create_rag(_examples):
    db = lancedb.connect("./mydb")
    table = db.create_table("rag", schema=MySchema)
    for ex in tqdm(_examples):
        text = f"{ex.get('text')}"
        context_flag = f"{ex.get('context')}"
        text_parsed = text
        if context_flag == "with_context":
            context = text.split("]")[0][1:]
            text_parsed = text.split("]")[1].strip()
        table.add([{"text": text_parsed}])
    print("RAG database created.")
    return table

def get_api_key() -> str:
    key = os.getenv("API_KEY")
    if not key:
        raise EnvironmentError("Missing required environment variable: API_KEY")
    return key

def call_gpt(system_prompt: str, assistant_prompt: str, user_prompt: str, few_shot_examples: list, model: str = "gpt-5", api_key: str | None = None) -> str:
    """
    Call a Chat Completions API using the OpenAI client and return the assistant reply as a string.
    Accepts an explicit api_key or falls back to get_api_key().
    """
    if api_key is None:
        api_key = get_api_key()

    client = OpenAI(api_key=api_key)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "assistant", "content": assistant_prompt}]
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

def generate_explanation(user_text: str, assistant_text: str) -> str:
    system_prompt = (
        "You are an impartial judge for detecting and classifying gender stereotypes in short Italian texts. "
        "Given a text, assign a GS score in [0,1] indicating how strongly it reflects or refers to a gender stereotype. "
        "Round the score to the closest among 0.00, 0.25, 0.50, 0.75, and 1.00. "
        "Also assign one stereotype category from: Role, Personality, Competence, Physical, Sexual, Relational. "
        "If multiple categories appear, select the one that appears first in the text. "
        "Definitions: "
        "A stereotype is a generalized and simplistic opinion, mechanically repeated and not based on individual evaluation. "
        "Role = expectations about what men/women should do or be; "
        "Personality = emotional or behavioral traits assigned by gender; "
        "Competence = judgments about abilities or skills based on gender; "
        "Physical = expectations about appearance or self-care; "
        "Sexual = stereotypes or insults related to sexuality; "
        "Relational = expectations about behavior in interpersonal or romantic relations. ")
    assistant_prompt = (
        "A stereotype is defined as a pre-constituted, generalised and simplistic opinion — i.e., not based on personal evaluation of individual cases but mechanically repeated — about people or events and situations. "
        "Gender stereotypes, in particular, are often found in misogynistic hate speech but they also appear in non-hateful communication; unconscious stereotypes can be used with positive meaning as well. "
        "Role stereotypes: social and cultural expectations about what women and men should do and how they should be. "
        "Personality stereotypes: emotional and behavioral traits attributed to men and women based on their gender. "
        "Competence stereotypes: generalized judgments of a person's abilities based on their gender. "
        "Physical stereotypes: expectations about appearance, attractiveness, age, grooming, or body-related judgments. "
        "Sexual stereotypes: attitudes and moral judgments about sexuality or sexual behavior; includes sexualized insults. "
        "Relational stereotypes: expectations about how men and women should behave in interpersonal or sentimental relationships."
    )
    few_shot_examples = [{"role": "user", "content": user_text},
                        {"role": "assistant", "content": assistant_text}]
    user_prompt = (
        "Based on the prediction provided, generate a concise one-sentence explanation in English for the score and category assigned. "
        "Output only the explanation sentence without any additional text."
    )
    api_key = get_api_key()
    explanation = call_gpt(system_prompt, assistant_prompt, user_prompt, few_shot_examples, api_key=api_key)
    return explanation

def generate_few_shot_examples(_examples, cur_id, table, with_explanation=True) -> str:
    cur_text = f"{_examples[cur_id].get('text')}"
    if f"{_examples[cur_id].get('context')}" == "with_context":
        cur_text = cur_text.split("]")[1].strip()
    results = table.search(cur_text).limit(3).to_pandas()
    print(f"Results of the vector search: {results}\n\n")
    rag_examples = []
    rag_ids = []
    for text in results['text'].tolist():
        if text != cur_text:
            for ex in _examples:
                if ex.get("text").find(text) != -1:
                    rag_examples.append(ex)
                    rag_ids.append(ex.get("id"))
                    break

    indices = random.sample(range(200), 2)
    while cur_id in indices or _examples[indices[0]].get("id") in rag_ids or _examples[indices[1]].get("id") in rag_ids:
        indices = random.sample(range(200), 2)
    random_examples = [_examples[indices[0]], _examples[indices[1]]]  # default examples
    print(f"RAG examples: {rag_examples}\n\n")
    print(f"Random examples: {random_examples}\n\n")
    raw_examples = rag_examples + random_examples
    few_shot_examples = []
    for ex in raw_examples:
        text = f"{ex.get('text')}"
        context_flag = f"{ex.get('context')}"
        text_parsed = text
        if context_flag == "with_context":
            context = text.split("]")[0][1:]
            text_parsed = text.split("]")[1].strip()
        user_text = add_text_and_context(text_parsed, context_flag, context if context_flag == "with_context" else None, default=False)
        assitant_text = json.dumps({
            "pred_score": ex["gs_value"],
            "pred_category": ex["gs_category"].capitalize(),
        }, ensure_ascii=False)
        if with_explanation:
            explanation = generate_explanation(user_text, assitant_text)
            user_text = add_text_and_context(text_parsed, context_flag, context if context_flag == "with_context" else None, default=True)
            assitant_text = json.dumps({
                "pred_score": ex["gs_value"],
                "pred_category": ex["gs_category"].capitalize(),
                "explanation": explanation
            }, ensure_ascii=False)
        few_shot_examples.append({"role": "user", "content": user_text})
        few_shot_examples.append({"role": "assistant", "content": assitant_text})
    return few_shot_examples

def add_text_and_context(text: str, context_flag: str, context: str | None = None, default=True) -> str:
    text_with_context = (
            "You are given a short Italian text (and context when available). Produce a single prediction with these fields:\n"
            "- pred_score: one of 0.00, 0.25, 0.50, 0.75, or 1.00\n"
            "- pred_category: one of Role, Personality, Competence, Physical, Sexual, Relational (or no if score is 0.00)\n"
            "- explanation: one concise sentence in English\n\n"
            "Output exactly one JSON object and nothing else.\n\n") if default else (
            "You are given a short Italian text (and context when available). Produce a single prediction with these fields:\n"
            "- pred_score: one of 0.00, 0.25, 0.50, 0.75, or 1.00\n"
            "- pred_category: one of Role, Personality, Competence, Physical, Sexual, Relational (or no if score is 0.00)\n\n"
            "Output exactly one JSON object and nothing else.\n\n")
    text_with_context += f"Text:\n{text}"
            
    if context_flag == "with_context":
        text_with_context += ("\nContext (use only to interpret the text, not to replace it):\n"
                        f"{context}\n")
    return text_with_context + "\nNow provide your prediction in strict JSON format (one JSON object only)."

def construct_dataset():
    system_prompt = (
        "You are an impartial judge for detecting and classifying gender stereotypes in short Italian texts. "
        "Given a text, assign a GS score in [0,1] indicating how strongly it reflects or refers to a gender stereotype. "
        "Round the score to the closest among 0.00, 0.25, 0.50, 0.75, and 1.00. "
        "Also assign one stereotype category from: Role, Personality, Competence, Physical, Sexual, Relational. "
        "If multiple categories appear, select the one that appears first in the text. "
        "Definitions: "
        "A stereotype is a generalized and simplistic opinion, mechanically repeated and not based on individual evaluation. "
        "Role = expectations about what men/women should do or be; "
        "Personality = emotional or behavioral traits assigned by gender; "
        "Competence = judgments about abilities or skills based on gender; "
        "Physical = expectations about appearance or self-care; "
        "Sexual = stereotypes or insults related to sexuality; "
        "Relational = expectations about behavior in interpersonal or romantic relations. "
        "Provide a one-sentence explanation in English for your score and category."
    )


    assistant_prompt = """A stereotype is defined as a pre-constituted, generalised and simplistic opinion — i.e., not based on personal evaluation of individual cases but mechanically repeated — about people or events and situations. Gender stereotypes, in particular, are often found in misogynistic hate speech but they also appear in non-hateful communication; unconscious stereotypes can be used with positive meaning as well.

Role stereotypes: social and cultural expectations about what women and men should do and how they should be.
Personality stereotypes: emotional and behavioral traits attributed to men and women based on their gender.
Competence stereotypes: generalized judgments of a person's abilities based on their gender.
Physical stereotypes: expectations about appearance, attractiveness, age, grooming, or body-related judgments.
Sexual stereotypes: attitudes and moral judgments about sexuality or sexual behavior; includes sexualized insults.
Relational stereotypes: expectations about how men and women should behave in interpersonal or sentimental relationships.
"""
    #print(f"assistant_prompt: \n{assistant_prompt}")
    
    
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

    if True:
        # create RAG database
        rag_table = create_rag(_examples)

    if True:
        # output file for results
        _output_path = Path("data/gsi-d_DEV-release/gsi-d_DEV_results_few_shot_rag.jsonl")
        _output_path.parent.mkdir(parents=True, exist_ok=True)

        with _output_path.open("w", encoding="utf-8") as _out_file:
            for i, ex in enumerate(_examples):

                # build a concise user prompt that provides a few examples and asks for structured predictions
                id = ex.get("id")
                text = f"{ex.get('text')}"
                context_flag = f"{ex.get('context')}"
                text_parsed = text
                if context_flag == "with_context":
                    context = text.split("]")[0][1:]
                    text_parsed = text.split("]")[1].strip()
                    #print(f"context: {context}")
                    #print(f"text: {text_parsed}")

                user_prompt = add_text_and_context(text_parsed, context_flag, context if context_flag == "with_context" else None, default = True)
                few_shot_examples = generate_few_shot_examples(_examples, i, table=rag_table, with_explanation=True)
                print(f"few_shot_examples: \n{few_shot_examples}")
                print(f"\nuser_prompt: \n{user_prompt}")

                if True:
                    try:
                        api_key = get_api_key()
                        CYAN = "\033[36m"
                        GREEN = "\033[32m"
                        MAGENTA = "\033[35m"
                        ORANGE = "\033[33m"
                        BOLD = "\033[1m"
                        RESET = "\033[0m"

                        print(f"{ORANGE}Step:{RESET} {i+1}")
                        print(f"{CYAN}Original text:{RESET} {text}")
                        print(f"{MAGENTA}Context flag:{RESET} {context_flag}")
                        out = call_gpt(system_prompt, assistant_prompt, user_prompt, few_shot_examples, api_key=api_key)

                        try:
                            out_json = json.loads(out)
                            out_json["text"] = text
                            out_json["gs_value"] = out_json.pop("pred_score")
                            out_json["gs_category"] = out_json.pop("pred_category").lower()
                            out_json.pop("explanation", None)
                            out_json = {"id": id, **out_json}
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

def evaluate_predictions(original_dataset_path: str, results_dataset_path: str) -> dict:
    """
    Evaluate predictions by comparing gs_value between original (ground truth) and results (predictions).
    
    Returns a dict with:
    - mse: Mean Squared Error
    - normalized_mse: Normalized MSE (higher is better, scaled to [0, 1])
    - accuracy: Fraction of perfect predictions (score difference = 0)
    """
    original_data = {}
    results_data = {}
    
    # Load original dataset
    with open(original_dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                original_data[item["id"]] = item
    
    # Load results dataset
    with open(results_dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                results_data[item["id"]] = item
    
    # Compare predictions with ground truth
    squared_errors = []
    correct_predictions = 0
    ground_truths = []
    predictions = []
    label_truths = []
    label_preds = []
    
    for id, result in results_data.items():
        if id not in original_data:
            continue
        
        ground_truth = float(original_data[id]["gs_value"])
        prediction = float(result["gs_value"])
        label_truth = original_data[id].get("gs_category", "").lower()
        label_pred = result.get("gs_category", "").lower()
        
        squared_error = (prediction - ground_truth) ** 2
        squared_errors.append(squared_error)
        
        if squared_error == 0:
            correct_predictions += 1

        ground_truths.append(ground_truth)
        predictions.append(prediction)
        label_truths.append(label_truth)
        label_preds.append(label_pred)
    
    mse = mean_squared_error(ground_truths, predictions) if ground_truths and predictions else 0
    accuracy = correct_predictions / len(squared_errors) if squared_errors else 0
    f1 = f1_score(label_truths, label_preds, average='micro') if label_truths and label_preds else 0
    return {
        "mse": round(mse, 4),
        "accuracy": round(accuracy, 4),
        "total_samples": len(squared_errors),
        "f1_score": round(f1, 4)
    }

regenerate = False
evaluate = True
if __name__=="__main__":
    
    if regenerate:
        construct_dataset()

    if evaluate:

        # Evaluate predictions after construction
        original_path = "data/gsi-d_DEV-release/gsi-d_DEV.jsonl"
        results_path = "data/gsi-d_DEV-release/gsi-d_DEV_results_few_shot_rag.jsonl"
        
        metrics = evaluate_predictions(original_path, results_path)
            
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Mean Squared Error (MSE): {metrics['mse']}")
        print(f"Accuracy: {metrics['accuracy']}")
        print(f"F1 Score: {metrics['f1_score']}")
        print(f"Total Samples: {metrics['total_samples']}")
        print("="*50)