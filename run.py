import os
import sys
import json
import yaml
from pathlib import Path
from pathlib import Path
from openai import OpenAI
import torch
from nn import MultiHeadRobertaEncoder
from predict import predict_with_nn, predict_with_llm
from utils import get_api_key, call_gpt


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)




if __name__=="__main__":
    config = load_config()
    
    # Load dataset
    dataset_path = Path("data/gsi-d_DEV-release/gsi-d_DEV.jsonl")
    examples = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(json.loads(line))
    
    if not examples:
        raise RuntimeError(f"No examples found at {dataset_path}")
    
    N_SAMPLES = 1
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    BOLD = "\033[1m"
    RESET = "\033[0m"
    
    if config["use_nn"]:
        device = config["training"]["device"]
        checkpoint_path = config["training"].get("checkpoint_path", "model_checkpoint.pt")
        
        # Try to load trained model, otherwise use fresh model
        from predict import load_trained_model
        model = load_trained_model(checkpoint_path, config, device)
        
        sample_examples = examples[:N_SAMPLES]
        texts = [ex["text"] for ex in sample_examples]
        
        print(f"{CYAN}Using neural network model{RESET}")
        predictions = predict_with_nn(model, texts, device, config)
        
        for ex, pred in zip(sample_examples, predictions):
            print(f"{CYAN}Original sentence:{RESET} {ex['text']}")
            print(f"{GREEN}Prediction:{RESET}\n{BOLD}{json.dumps(pred, indent=2)}{RESET}\n")
    else:
        api_key = get_api_key()
        sample_examples = examples[:N_SAMPLES]
        
        print(f"{CYAN}Using LLM-based model{RESET}")
        predictions = predict_with_llm(sample_examples, api_key, config)
        
        for ex, pred in zip(sample_examples, predictions):
            print(f"{CYAN}Original sentence:{RESET} {ex['text']}")
            print(f"{GREEN}Output:{RESET}\n{BOLD}{pred}{RESET}\n")
