import torch
import json
import random
from pathlib import Path
from nn import MultiHeadRobertaEncoder
from utils import call_gpt, get_api_key


def load_trained_model(checkpoint_path, config, device):
    """Load a trained model from checkpoint."""
    model = MultiHeadRobertaEncoder(config).to(device)
    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model from {checkpoint_path}")
    return model


def predict_with_nn(model, texts, device, config, comments=None):
    """Predict using the neural network model."""
    model.eval()
    with torch.no_grad():
        encoded = model.encode_text(texts, max_length=config["training"]["max_length"], device=device)
        
        if comments is not None and model.architecture_mode == "dual_encoder":
            encoded_comments = model.encode_text(comments, max_length=config["training"]["max_length"], device=device)
            # Rename keys to match forward method expectations
            encoded["input_ids_comment"] = encoded_comments["input_ids"]
            encoded["attention_mask_comment"] = encoded_comments["attention_mask"]
            
        outputs = model(**encoded)
    
    category_map = ["Role", "Personality", "Competence", "Physical", "Sexual", "Relational"]
    
    results = []
    for i in range(len(texts)):
        pred = {}
        if "classification" in outputs:
            class_idx = outputs["classification"][i].argmax().item()
            pred["category"] = category_map[class_idx]
        if "regression" in outputs:
            pred["score"] = outputs["regression"][i].item()
        results.append(pred)
    
    return results


# ============================================================================
# LLM-based Prediction Functions (from GSI-olga)
# ============================================================================

def add_text_and_context(text: str, context_flag: str, context: str | None = None, default=True) -> str:
    """Build user prompt with text and optional context."""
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


def generate_explanation(user_text: str, assistant_text: str) -> str:
    """Generate explanation for a prediction using LLM."""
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


def predict_zero_shot(examples, api_key=None, model="gpt-5"):
    """
    Zero-shot prediction using LLM (from GSI-olga run_other.py).
    
    Args:
        examples: List of dicts with 'id', 'text', 'context' fields
        api_key: Optional API key
        model: Model name (default: gpt-5)
    
    Returns:
        List of prediction dicts with 'id', 'gs_value', 'gs_category'
    """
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
    
    if api_key is None:
        api_key = get_api_key()
    
    results = []
    for ex in examples:
        text = f"{ex.get('text')}"
        context_flag = f"{ex.get('context')}"
        text_parsed = text
        if context_flag == "with_context":
            context = text.split("]")[0][1:]
            text_parsed = text.split("]")[1].strip()
        
        user_prompt = add_text_and_context(text_parsed, context_flag, context if context_flag == "with_context" else None, default=True)
        
        out = call_gpt(system_prompt, assistant_prompt, user_prompt, few_shot_examples=None, model=model, api_key=api_key)
        
        try:
            out_json = json.loads(out)
            out_json["text"] = text
            out_json["gs_value"] = out_json.pop("pred_score")
            out_json["gs_category"] = out_json.pop("pred_category").lower()
            out_json.pop("explanation", None)
            out_json = {"id": ex.get("id"), **out_json}
            results.append(out_json)
        except Exception as e:
            print(f"Failed to parse output for {ex.get('id')}: {e}")
            results.append({"id": ex.get("id"), "error": str(e)})
    
    return results


def generate_few_shot_examples(_examples, cur_id, with_explanation=True) -> list:
    """Generate few-shot examples by random sampling (from GSI-olga run_fs.py)."""
    indices = random.sample(range(len(_examples)), 4)
    print(f"indices of few_shot_examples: {indices}")
    few_shot_examples = []
    for i in indices:
        text = f"{_examples[i].get('text')}"
        context_flag = f"{_examples[i].get('context')}"
        text_parsed = text
        context = None
        if context_flag == "with_context" and "[" in text and "]" in text:
            context = text.split("]")[0][1:]
            text_parsed = text.split("]")[1].strip()
        user_text = add_text_and_context(text_parsed, context_flag, context, default=False)
        assitant_text = json.dumps({
            "pred_score": _examples[i]["gs_value"],
            "pred_category": _examples[i]["gs_category"].capitalize(),
        }, ensure_ascii=False)
        if with_explanation:
            explanation = generate_explanation(user_text, assitant_text)
            user_text = add_text_and_context(text_parsed, context_flag, context, default=True)
            assitant_text = json.dumps({
                "pred_score": _examples[i]["gs_value"],
                "pred_category": _examples[i]["gs_category"].capitalize(),
                "explanation": explanation
            }, ensure_ascii=False)
        few_shot_examples.append({"role": "user", "content": user_text})
        few_shot_examples.append({"role": "assistant", "content": assitant_text})
    return few_shot_examples


def predict_few_shot(examples, shot_examples, api_key=None, model="gpt-5", with_explanation=False):
    """
    Few-shot prediction using LLM with random sampling (from GSI-olga run_fs.py).
    
    Args:
        examples: List of dicts to predict
        shot_examples: List of dicts to use for few-shot examples
        api_key: Optional API key
        model: Model name
        with_explanation: Whether to generate explanations for few-shot examples
    
    Returns:
        List of prediction dicts
    """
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
    
    if api_key is None:
        api_key = get_api_key()
    
    results = []
    for i, ex in enumerate(examples):
        text = f"{ex.get('text')}"
        context_flag = f"{ex.get('context')}"
        text_parsed = text
        if context_flag == "with_context":
            context = text.split("]")[0][1:]
            text_parsed = text.split("]")[1].strip()

        user_prompt = add_text_and_context(text_parsed, context_flag, context if context_flag == "with_context" else None, default=with_explanation)
        few_shot_examples_list = generate_few_shot_examples(shot_examples, i, with_explanation=with_explanation)
        
        out = call_gpt(system_prompt, assistant_prompt, user_prompt, few_shot_examples_list, model=model, api_key=api_key)

        try:
            out_json = json.loads(out)
            out_json["text"] = text
            out_json["gs_value"] = out_json.pop("pred_score")
            out_json["gs_category"] = out_json.pop("pred_category").lower()
            out_json.pop("explanation", None)
            out_json = {"id": ex.get("id"), **out_json}
            results.append(out_json)
        except Exception as e:
            print(f"Failed to parse output for {ex.get('id')}: {e}")
            results.append({"id": ex.get("id"), "error": str(e)})
    
    return results


# Note: predict_few_shot_rag requires lancedb and is more complex
# It can be added later if needed
