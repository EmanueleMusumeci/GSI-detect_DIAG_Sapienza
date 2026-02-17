#!/usr/bin/env python3
import argparse
import yaml
import sys
from pathlib import Path

# Import modules
import train
import run_inference
import run


def main():
    parser = argparse.ArgumentParser(description="Gender Stereotype Project Unified Interface")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # --- Train Subcommand ---
    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument("--config", type=str, default="configs/config_paper.yaml", help="Path to config file")
    train_parser.add_argument("--val-split", type=float, default=0.0, help="Validation split ratio")
    train_parser.add_argument("--output", type=str, default=None, help="Output path for model checkpoint")
    train_parser.add_argument("--load-checkpoint", type=str, default=None, help="Path to checkpoint to load")
    train_parser.add_argument("--two-stage", action="store_true", help="Enable two-stage training")
    train_parser.add_argument("--test-split", type=float, default=0.0, help="Test split ratio")
    train_parser.add_argument("--test-data", type=str, default=None, help="Path to external test data")
    
    # --- Evaluate Subcommand ---
    eval_parser = subparsers.add_parser("evaluate", help="Run predictions/evaluation")
    eval_parser.add_argument("--config", type=str, default="configs/config_paper.yaml", help="Path to config file")
    eval_parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (optional for LLM mode)")
    eval_parser.add_argument("--test-data", type=str, required=True, help="Path to test data")
    eval_parser.add_argument("--output-dir", type=str, default=None, help="Output directory for predictions")
    eval_parser.add_argument("--mode", type=str, default=None, 
                            choices=["nn", "zero_shot", "few_shot"],
                            help="Evaluation mode (overrides config use_nn)")
    eval_parser.add_argument("--examples", type=str, default=None, help="Path to examples JSONL file for few-shot mode")
    

    # --- Interactive Subcommand ---
    interactive_parser = subparsers.add_parser("interactive", help="Run interactive session")
    interactive_parser.add_argument("--config", type=str, default="configs/config_paper.yaml", help="Path to config file")
    interactive_parser.add_argument("--mode", type=str, default="zero_shot", 
                                   choices=["nn", "zero_shot", "few_shot"], 
                                   help="Prediction mode: nn (neural network), zero_shot (LLM), few_shot (LLM)")
    interactive_parser.add_argument("--examples", type=str, default=None, help="Path to examples JSONL file for few-shot mode")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train.train(args)
    elif args.command == "evaluate":
        # Load examples for few-shot mode if provided
        shot_examples = None
        if hasattr(args, 'examples') and args.examples:
            import json
            shot_examples = []
            ex_path = Path(args.examples)
            if ex_path.exists():
                with ex_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            shot_examples.append(json.loads(line))
        
        # Add shot_examples to args if needed, or pass it explicitly
        if shot_examples:
            args.shot_examples = shot_examples
        else:
            args.shot_examples = None
            
        run_inference.run_prediction(args)
    elif args.command == "interactive":
        # Load config for interactive session
        config_path = Path(args.config)
        if not config_path.exists():
             print(f"Error: Config file not found at {args.config}")
             sys.exit(1)

        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
        
        # Load few-shot examples if provided
        shot_examples = None
        if args.examples:
            import json
            shot_examples = []
            ex_path = Path(args.examples)
            if ex_path.exists():
                with ex_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            shot_examples.append(json.loads(line))
            else:
                print(f"Warning: Examples file not found at {args.examples}")

        run.interactive_session(config, mode=args.mode, shot_examples=shot_examples)
    else:
        parser.print_help()



if __name__ == "__main__":
    main()
