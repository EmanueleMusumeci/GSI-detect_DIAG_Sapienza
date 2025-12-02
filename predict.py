import torch
import json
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


def predict_with_nn(model, texts, device, config):
    """Predict using the neural network model."""
    model.eval()
    with torch.no_grad():
        encoded = model.encode_text(texts, max_length=config["training"]["max_length"], device=device)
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


def predict_with_llm(examples, api_key, config):
    """Predict using the LLM-based model."""
    system_prompt = "You are an impartial assistant that analyzes text for gender stereotypes. Analyze the contents of this text to identify any gender stereotype. Assign a score from 0 to 1, where 0 means no stereotype and 1 means very strong stereotype. Also assign the correct stereotype category from the following list: Role, Personality, Competence, Physical, Sexual, Relational"
    
    assistant_prompt = "Role stereotypes: They include social and cultural expectations about what women and men should do and about how they should be; "\
        "Personality stereotypes: They assign emotional and behavioral traits to men and women based on their gender; "\
        "Competence stereotypes: They include generalized judgments of a person's abilities based on his/her gender; "\
        "Physical stereotypes: They refer to the expectations about the physical aspect of men and (especially) women and all aspects of personal care in general; "\
        "Sexual stereotypes: They refer to the attitude and behavior that men and women have with respect to sexuality; "\
        "Relational Stereotypes: They refer to the way in which women and men should behave in interpersonal/sentimental relations."
    
    results = []
    for ex in examples:
        sentence = ex.get('text')
        user_prompt = f"You are given short Italian texts and their metadata. For each example produce a prediction "\
            f"with these fields: id, pred_score (0.00-1.00 two decimals), pred_category (one of Role, Personality, "\
            f"Competence, Physical, Sexual, Relational), and a one-sentence explanation in English. "\
            f"Output one JSON object per line (JSONL). Do not output any additional commentary.\n\n"\
            f"This is the sentence\n\n{sentence}\n\n"\
            f"Now predict for the provided examples in the exact JSONL format described above."
        
        out = call_gpt(system_prompt, assistant_prompt, user_prompt, api_key=api_key, model=config["llm"]["model"])
        results.append(out)
    
    return results
