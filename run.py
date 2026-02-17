import os
import sys
import json
import yaml
from pathlib import Path
import torch
from nn import MultiHeadRobertaEncoder
from predict import predict_with_nn, predict_zero_shot, predict_few_shot
from utils import get_api_key, get_device


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def interactive_session(config=None, mode="zero_shot", shot_examples=None):
    """
    Interactive session supporting three modes:
    - nn: Neural network prediction
    - zero_shot: Zero-shot LLM prediction
    - few_shot: Few-shot LLM prediction
    """
    if config is None:
        config = load_config()
    
    # Load dataset
    dataset_path = Path("data/gsi-d_DEV-release/gsi-d_DEV.jsonl")
    examples = []
    if dataset_path.exists():
        with dataset_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                examples.append(json.loads(line))
    else:
        print(f"Warning: Dataset not found at {dataset_path}. Using dummy examples.")
        examples = [{"text": "Dummy text for testing.", "id": "dummy_1", "context": "no_context"}]
    
    if not examples:
        raise RuntimeError(f"No examples found at {dataset_path}")
    
    N_SAMPLES = 1
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    BOLD = "\033[1m"
    RESET = "\033[0m"
    
    sample_examples = examples[:N_SAMPLES]
    
    # Route to appropriate prediction method
    if mode == "nn":
        device = get_device(config["training"]["device"])
        checkpoint_path = config["training"].get("checkpoint_path", "model_checkpoint.pt")
        
        # Try to load trained model
        from predict import load_trained_model
        try:
            model = load_trained_model(checkpoint_path, config, device)
            print(f"{CYAN}Using neural network model loaded from {checkpoint_path}{RESET}")
            
            texts = [ex["text"] for ex in sample_examples]
            comments = None
            if config["model"].get("architecture_mode") == "dual_encoder":
                comment_field = config.get("comment_field", "llm_comment")
                comments = [ex.get(comment_field, "") for ex in sample_examples]
            
            predictions = predict_with_nn(model, texts, device, config, comments=comments)
            
            for ex, pred in zip(sample_examples, predictions):
                print(f"{CYAN}Original sentence:{RESET} {ex['text']}")
                print(f"{GREEN}Prediction:{RESET}\n{BOLD}{json.dumps(pred, indent=2)}{RESET}\n")
        except Exception as e:
            print(f"{CYAN}Failed to load NN model: {e}{RESET}")
            raise
    
    elif mode == "zero_shot":
        api_key = get_api_key()
        model_name = config.get("llm", {}).get("model", "gpt-5")
        
        print(f"{CYAN}Using LLM-based model (zero-shot){RESET}")
        predictions = predict_zero_shot(sample_examples, api_key=api_key, model=model_name)
        
        for pred in predictions:
            print(f"{CYAN}Original sentence:{RESET} {pred.get('text', 'N/A')}")
            print(f"{GREEN}Output:{RESET}\n{BOLD}{json.dumps(pred, indent=2)}{RESET}\n")
    
    elif mode == "few_shot":
        if not shot_examples:
            raise ValueError("Few-shot mode requires shot_examples to be provided")
        
        api_key = get_api_key()
        model_name = config.get("llm", {}).get("model", "gpt-5")
        with_explanation = config.get("llm", {}).get("with_explanation", False)
        
        print(f"{CYAN}Using LLM-based model (few-shot with {len(shot_examples)} examples){RESET}")
        predictions = predict_few_shot(sample_examples, shot_examples, api_key=api_key, model=model_name, with_explanation=with_explanation)
        
        for pred in predictions:
            print(f"{CYAN}Original sentence:{RESET} {pred.get('text', 'N/A')}")
            print(f"{GREEN}Output:{RESET}\n{BOLD}{json.dumps(pred, indent=2)}{RESET}\n")
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose from: nn, zero_shot, few_shot")


if __name__=="__main__":
    interactive_session()
