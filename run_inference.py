#!/usr/bin/env python3
"""
Standalone script to run predictions on test dataset using a trained checkpoint.
Uses the same pipeline as training (architecture mode, comment field, etc).
"""
import argparse
import yaml
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from nn import MultiHeadRobertaEncoder
from dataset import GenderStereotypeDataset
import json

def save_predictions(model, loader, device, config, dataset, output_dir, model_name):
    """Generate JSONL predictions for submission."""
    model.eval()
    results = []
    
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            input_ids_comment = batch.get("input_ids_comment")
            if input_ids_comment is not None:
                input_ids_comment = input_ids_comment.to(device)
                
            attention_mask_comment = batch.get("attention_mask_comment")
            if attention_mask_comment is not None:
                attention_mask_comment = attention_mask_comment.to(device)
            
            outputs = model(input_ids, attention_mask, input_ids_comment, attention_mask_comment)
            
            batch_size = input_ids.size(0)
            for i in range(batch_size):
                item = {}
                item["id"] = batch["id"][i] if "id" in batch else "unknown"
                item["text"] = batch["text_main"][i] if "text_main" in batch else ""
                
                # gs_value (Prediction)
                if config["tasks"]["regression"]["enabled"]:
                    score = outputs["regression"][i].item()
                    item["gs_value"] = f"{score:.2f}"
                else:
                    item["gs_value"] = "0.00"
                
                # gs_category (Prediction)
                if config["tasks"]["classification"]["enabled"]:
                    pred_idx = outputs["classification"][i].argmax().item()
                    item["gs_category"] = dataset.get_category_name(pred_idx)
                else:
                    item["gs_category"] = "no"
                
                results.append(item)
    
    # Save JSONL
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    jsonl_file = output_dir / f"{model_name}_test_predictions.jsonl"
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"✓ Saved {len(results)} predictions to {jsonl_file}")
    return jsonl_file


def save_llm_predictions(predictions, output_dir, model_name):
    """Save LLM predictions to JSONL."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    jsonl_file = output_dir / f"{model_name}_test_predictions.jsonl"
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for item in predictions:
            # Predictions from predict.py already have gs_value and gs_category
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"✓ Saved {len(predictions)} evaluation results to {jsonl_file}")
    return jsonl_file


def run_prediction(args):
    """
    Main prediction function callable from other scripts.
    args: Namespace or dict with keys mirroring the argparse arguments.
    """
    # Ensure args is an object with attributes if passed as dict
    if isinstance(args, dict):
        class Args:
            pass
        for k, v in args.items():
            setattr(Args, k, v)
        args = Args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Determine mode
    mode = args.mode if args.mode else ("nn" if config.get("use_nn", True) else "zero_shot")
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.checkpoint:
        output_dir = Path(args.checkpoint).parent
    else:
        output_dir = Path("results/evaluation")
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = mode
    if mode == "nn" and args.checkpoint:
        model_name = Path(args.checkpoint).parent.name
    
    print(f"{'='*60}")
    print(f"Running Evaluation (Mode: {mode})")
    print(f"{'='*60}")
    print(f"Config: {args.config}")
    if mode == "nn":
        print(f"Checkpoint: {args.checkpoint}")
    print(f"Test data: {args.test_data}")
    print(f"Output directory: {output_dir}")
    print(f"")
    
    if mode == "nn":
        if not args.checkpoint:
            raise ValueError("Evaluation in 'nn' mode requires --checkpoint")
            
        device = config["training"]["device"]
        # Load checkpoint
        print("Loading checkpoint...")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        
        # Create model
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])
        
        # Create temporary dataset to get category map
        temp_data_path = config["training"]["train_data"]
        temp_dataset = GenderStereotypeDataset(
            temp_data_path,
            tokenizer,
            max_length=config["training"]["max_length"]
        )
        
        # Initialize model
        model = MultiHeadRobertaEncoder(config, category_map=temp_dataset.category_map).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        print(f"✓ Loaded model from {args.checkpoint}")
        
        # Load test dataset
        print("Loading test dataset...")
        test_dataset = GenderStereotypeDataset(
            args.test_data,
            tokenizer,
            max_length=config["training"]["max_length"],
            architecture_mode=config["model"].get("architecture_mode", "concatenation"),
            comment_field=config.get("comment_field", "llm_comment"),
            return_metadata=True,
            pos_vocab=temp_dataset.pos_vocab if hasattr(temp_dataset, 'pos_vocab') else None,
            srl_vocab=temp_dataset.srl_vocab if hasattr(temp_dataset, 'srl_vocab') else None,
            freeze_vocab=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=0
        )
        
        print(f"✓ Loaded {len(test_dataset)} test samples")
        print("Generating predictions...")
        output_file = save_predictions(model, test_loader, device, config, test_dataset, output_dir, model_name)

    elif mode in ["zero_shot", "few_shot"]:
        # Load test data manually for LLM pipelines
        print(f"Loading test data from {args.test_data}...")
        test_examples = []
        with open(args.test_data, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    test_examples.append(json.loads(line))
        
        print(f"✓ Loaded {len(test_examples)} test samples")
        
        from predict import predict_zero_shot, predict_few_shot
        from utils import get_api_key
        
        api_key = get_api_key()
        llm_model = config.get("llm", {}).get("model", "gpt-5")
        
        if mode == "zero_shot":
            print(f"Running zero-shot evaluation with {llm_model}...")
            predictions = predict_zero_shot(test_examples, api_key=api_key, model=llm_model)
        else: # few_shot
            if not hasattr(args, 'shot_examples') or not args.shot_examples:
                raise ValueError("Few-shot evaluation requires --examples")
            print(f"Running few-shot evaluation with {llm_model}...")
            with_explanation = config.get("llm", {}).get("with_explanation", False)
            predictions = predict_few_shot(test_examples, args.shot_examples, api_key=api_key, model=llm_model, with_explanation=with_explanation)
            
        output_file = save_llm_predictions(predictions, output_dir, model_name)
    
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    
    print(f"")
    print(f"{'='*60}")
    print(f"Predictions Complete!")
    print(f"{'='*60}")
    print(f"Output: {output_file}")
    
    # Show sample predictions
    print(f"")
    print("Sample predictions:")
    with open(output_file, "r") as f:
        for i, line in enumerate(f):
            if i < 3:
                pred = json.loads(line)
                print(f"  {pred['id']}: category={pred['gs_category']}, score={pred['gs_value']}")
            else:
                break

def main():
    parser = argparse.ArgumentParser(description="Run predictions on test dataset")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--test-data", type=str, required=True, help="Path to test data")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for predictions")
    
    args = parser.parse_args()
    run_prediction(args)

if __name__ == "__main__":
    main()

