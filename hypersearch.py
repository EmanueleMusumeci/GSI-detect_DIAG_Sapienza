"""Hyperparameter search for gender stereotype model.

Usage:
    python hypersearch.py --search-type grid
    python hypersearch.py --search-type random --n-trials 20
    python hypersearch.py --search-type optuna --n-trials 50
"""
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from nn import MultiHeadRobertaEncoder
from dataset import GenderStereotypeDataset
from train import train_epoch, evaluate
import copy
import random
import json


def create_config_with_params(base_config, params):
    """Create a new config dict with hyperparameters overridden."""
    config = copy.deepcopy(base_config)
    
    # Update config with hyperparameters
    if "learning_rate" in params:
        config["training"]["learning_rate"] = params["learning_rate"]
    if "batch_size" in params:
        config["training"]["batch_size"] = params["batch_size"]
    if "dropout" in params:
        config["model"]["dropout"] = params["dropout"]
    if "hidden_sizes" in params:
        config["model"]["shared_mlp"]["hidden_sizes"] = params["hidden_sizes"]
    if "num_epochs" in params:
        config["training"]["num_epochs"] = params["num_epochs"]
    
    return config


def train_and_evaluate(config, train_dataset, val_dataset, device, category_map=None):
    """Train a model with given config and return validation metrics."""
    model = MultiHeadRobertaEncoder(config, category_map=category_map).to(device)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    
    for epoch in range(config["training"]["num_epochs"]):
        train_loss = train_epoch(model, train_loader, optimizer, device, config)
        val_loss, val_acc = evaluate(model, val_loader, device, config)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
    
    return best_val_loss, best_val_acc


def grid_search(base_config, param_grid, train_dataset, val_dataset, device, category_map=None):
    """Perform grid search over hyperparameters."""
    print("Starting Grid Search...")
    print(f"Parameter grid: {param_grid}")
    
    results = []
    
    # Generate all combinations
    def generate_combinations(grid, current={}, index=0):
        keys = list(grid.keys())
        if index == len(keys):
            yield current.copy()
            return
        
        key = keys[index]
        for value in grid[key]:
            current[key] = value
            yield from generate_combinations(grid, current, index + 1)
    
    trial_num = 0
    for params in generate_combinations(param_grid):
        trial_num += 1
        print(f"\nTrial {trial_num}: {params}")
        
        config = create_config_with_params(base_config, params)
        val_loss, val_acc = train_and_evaluate(config, train_dataset, val_dataset, device, category_map)
        
        result = {
            "trial": trial_num,
            "params": params,
            "val_loss": val_loss,
            "val_acc": val_acc
        }
        results.append(result)
        
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    return results


def random_search(base_config, param_distributions, n_trials, train_dataset, val_dataset, device, category_map=None):
    """Perform random search over hyperparameters."""
    print(f"Starting Random Search with {n_trials} trials...")
    print(f"Parameter distributions: {param_distributions}")
    
    results = []
    
    for trial_num in range(1, n_trials + 1):
        # Sample random parameters
        params = {}
        for key, values in param_distributions.items():
            params[key] = random.choice(values)
        
        print(f"\nTrial {trial_num}/{n_trials}: {params}")
        
        config = create_config_with_params(base_config, params)
        val_loss, val_acc = train_and_evaluate(config, train_dataset, val_dataset, device, category_map)
        
        result = {
            "trial": trial_num,
            "params": params,
            "val_loss": val_loss,
            "val_acc": val_acc
        }
        results.append(result)
        
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    return results


def optuna_search(base_config, n_trials, train_dataset, val_dataset, device, category_map=None):
    """Perform hyperparameter search using Optuna."""
    try:
        import optuna
    except ImportError:
        print("Optuna not installed. Install with: pip install optuna")
        return []
    
    print(f"Starting Optuna Search with {n_trials} trials...")
    
    def objective(trial):
        # Define search space
        params = {
            "learning_rate": trial.suggest_loguniform("learning_rate", 1e-6, 1e-3),
            "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32, 64]),
            "dropout": trial.suggest_uniform("dropout", 0.0, 0.5),
            "num_epochs": trial.suggest_int("num_epochs", 2, 5),
        }
        
        # Suggest hidden sizes
        n_layers = trial.suggest_int("n_layers", 1, 3)
        hidden_sizes = []
        for i in range(n_layers):
            size = trial.suggest_categorical(f"hidden_size_{i}", [128, 256, 512])
            hidden_sizes.append(size)
        params["hidden_sizes"] = hidden_sizes
        
        config = create_config_with_params(base_config, params)
        val_loss, val_acc = train_and_evaluate(config, train_dataset, val_dataset, device, category_map)
        
        return val_loss
    
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    
    print("\nBest trial:")
    print(f"  Val Loss: {study.best_trial.value:.4f}")
    print(f"  Params: {study.best_trial.params}")
    
    # Convert to results format
    results = []
    for i, trial in enumerate(study.trials):
        result = {
            "trial": i + 1,
            "params": trial.params,
            "val_loss": trial.value,
            "val_acc": None  # Optuna only tracks the objective
        }
        results.append(result)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter search for gender stereotype model")
    parser.add_argument("--search-type", choices=["grid", "random", "optuna"], default="grid",
                        help="Type of hyperparameter search")
    parser.add_argument("--n-trials", type=int, default=10,
                        help="Number of trials for random/optuna search")
    parser.add_argument("--val-split", type=float, default=0.2,
                        help="Validation split ratio")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to base config file")
    parser.add_argument("--output", type=str, default="hypersearch_results.json",
                        help="Output file for results")
    
    args = parser.parse_args()
    
    # Load base config
    with open(args.config, "r") as f:
        base_config = yaml.safe_load(f)
    
    device = base_config["training"]["device"]
    
    # Load full dataset and get category_map
    from transformers import AutoTokenizer
    temp_tokenizer = AutoTokenizer.from_pretrained(base_config["model"]["name"])
    full_dataset = GenderStereotypeDataset(
        base_config["training"]["train_data"],
        temp_tokenizer,
        max_length=base_config["training"]["max_length"]
    )
    
    # Get category_map from dataset
    category_map = full_dataset.category_map
    print(f"Using category_map from dataset: {len([v for v in category_map.values() if v >= 0])} classes")
    
    # Split into train/val
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f"Dataset split: {train_size} train, {val_size} val")
    
    # Define search space
    if args.search_type == "grid":
        param_grid = {
            "learning_rate": [1e-5, 2e-5, 5e-5],
            "batch_size": [16, 32],
            "dropout": [0.1, 0.2],
            "hidden_sizes": [[256, 256], [512, 256]],
            "num_epochs": [3]
        }
        results = grid_search(base_config, param_grid, train_dataset, val_dataset, device, category_map)
    
    elif args.search_type == "random":
        param_distributions = {
            "learning_rate": [1e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4],
            "batch_size": [8, 16, 32, 64],
            "dropout": [0.0, 0.1, 0.2, 0.3],
            "hidden_sizes": [[128], [256], [512], [256, 256], [512, 256], [256, 128]],
            "num_epochs": [2, 3, 4, 5]
        }
        results = random_search(base_config, param_distributions, args.n_trials, 
                                train_dataset, val_dataset, device, category_map)
    
    elif args.search_type == "optuna":
        results = optuna_search(base_config, args.n_trials, train_dataset, val_dataset, device, category_map)
    
    # Find best result
    best_result = min(results, key=lambda x: x["val_loss"])
    
    print("\n" + "="*60)
    print("Hyperparameter Search Complete!")
    print("="*60)
    print(f"\nBest configuration:")
    print(f"  Trial: {best_result['trial']}")
    print(f"  Params: {best_result['params']}")
    print(f"  Val Loss: {best_result['val_loss']:.4f}")
    if best_result.get('val_acc') is not None:
        print(f"  Val Acc: {best_result['val_acc']:.4f}")
    
    # Save results
    output = {
        "search_type": args.search_type,
        "best_result": best_result,
        "all_results": results
    }
    
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to {args.output}")
    
    # Save best config
    best_config = create_config_with_params(base_config, best_result["params"])
    best_config_path = "config_best.yaml"
    with open(best_config_path, "w") as f:
        yaml.dump(best_config, f, default_flow_style=False)
    
    print(f"Best config saved to {best_config_path}")


if __name__ == "__main__":
    main()
