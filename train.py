import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from pathlib import Path
from nn import MultiHeadRobertaEncoder
from dataset import GenderStereotypeDataset
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
import pandas as pd
import json
import os


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses on hard examples and down-weights easy examples.
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Class weights (tensor)
        self.gamma = gamma  # Focusing parameter (higher = more focus on hard examples)
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits
            targets: (N,) class indices
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        p_t = torch.exp(-ce_loss)  # Probability of correct class
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def train_epoch(model, dataloader, optimizer, device, config, class_weights=None, scheduler=None):
    """Train for one epoch. Uses CrossEntropyLoss (weighted if class_weights provided)."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    tasks = config["tasks"]
    
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        
        input_ids_comment = batch.get("input_ids_comment")
        if input_ids_comment is not None:
            input_ids_comment = input_ids_comment.to(device)
            
        attention_mask_comment = batch.get("attention_mask_comment")
        if attention_mask_comment is not None:
            attention_mask_comment = attention_mask_comment.to(device)
        
        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask, input_ids_comment, attention_mask_comment)
        
        loss = 0
        
        if tasks["classification"]["enabled"]:
            category_labels = batch["category"].to(device)
            # Use CrossEntropyLoss (weighted if class_weights provided)
            # Label smoothing helps prevent overconfident predictions
            if class_weights is not None:
                cls_loss = F.cross_entropy(outputs["classification"], category_labels, 
                                          weight=class_weights, label_smoothing=0.1)
            else:
                cls_loss = F.cross_entropy(outputs["classification"], category_labels,
                                          label_smoothing=0.1)
            loss += cls_loss
            
            # Track predictions for F1
            preds = outputs["classification"].argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(category_labels.cpu().numpy())
            
        if tasks["regression"]["enabled"]:
            score_labels = batch["score"].to(device).unsqueeze(1).float()
            reg_loss = nn.MSELoss()(outputs["regression"], score_labels)
            loss += reg_loss
        
        loss.backward()
        
        # Gradient clipping to prevent training instability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate metrics
    if tasks["classification"]["enabled"] and len(all_preds) > 0:
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        return avg_loss, accuracy, f1
    
    return avg_loss, 0.0, 0.0


def evaluate(model, dataloader, device, config):
    """Evaluate model and return metrics + prediction distribution."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    tasks = config["tasks"]
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            input_ids_comment = batch.get("input_ids_comment")
            if input_ids_comment is not None:
                input_ids_comment = input_ids_comment.to(device)
                
            attention_mask_comment = batch.get("attention_mask_comment")
            if attention_mask_comment is not None:
                attention_mask_comment = attention_mask_comment.to(device)
            
            outputs = model(input_ids, attention_mask, input_ids_comment, attention_mask_comment)
            
            loss = 0
            
            if tasks["classification"]["enabled"]:
                category_labels = batch["category"].to(device)
                cls_loss = F.cross_entropy(outputs["classification"], category_labels)
                loss += cls_loss
                
                preds = outputs["classification"].argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(category_labels.cpu().numpy())
            
            if tasks["regression"]["enabled"]:
                score_labels = batch["score"].to(device).unsqueeze(1).float()
                reg_loss = nn.MSELoss()(outputs["regression"], score_labels)
                loss += reg_loss
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate metrics
    if tasks["classification"]["enabled"] and len(all_preds) > 0:
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        # Prediction distribution for debugging
        pred_dist = np.bincount(all_preds, minlength=7)
        label_dist = np.bincount(all_labels, minlength=7)
        return avg_loss, accuracy, f1, pred_dist, label_dist
    
    return avg_loss, 0.0, 0.0, None, None


def save_predictions_combined(model, loader, device, config, dataset, name, output_dir, model_name):
    """Generate both CSV and JSONL outputs in a single inference pass."""
    if loader is None: return
    model.eval()
    
    results = []
    jsonl_results = []
    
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
                # CSV item (for analysis)
                csv_item = {}
                if "id" in batch: 
                    csv_item["id"] = batch["id"][i]
                if "text_main" in batch: 
                    csv_item["text"] = batch["text_main"][i]
                
                if config["tasks"]["classification"]["enabled"]:
                    pred_idx = outputs["classification"][i].argmax().item()
                    csv_item["pred_category"] = dataset.get_category_name(pred_idx)
                    csv_item["true_category"] = dataset.get_category_name(batch["category"][i].item())
                    
                if config["tasks"]["regression"]["enabled"]:
                    csv_item["pred_score"] = outputs["regression"][i].item()
                    csv_item["true_score"] = batch["score"][i].item()
                    
                if config["tasks"]["toxicity"]["enabled"]:
                    csv_item["pred_toxicity"] = outputs["toxicity"][i].item()
                    csv_item["true_toxicity"] = batch["toxicity_score"][i].item()
                
                results.append(csv_item)
                
                # JSONL item (for submission)
                jsonl_item = {}
                jsonl_item["id"] = batch["id"][i] if "id" in batch else "unknown"
                jsonl_item["text"] = batch["text_main"][i] if "text_main" in batch else ""
                
                # gs_value (Prediction)
                if config["tasks"]["regression"]["enabled"]:
                    score = outputs["regression"][i].item()
                    jsonl_item["gs_value"] = f"{score:.2f}"
                else:
                    jsonl_item["gs_value"] = "0.00"
                
                # gs_category (Prediction)
                if config["tasks"]["classification"]["enabled"]:
                    pred_idx = outputs["classification"][i].argmax().item()
                    jsonl_item["gs_category"] = dataset.get_category_name(pred_idx)
                else:
                    jsonl_item["gs_category"] = "no"
                
                jsonl_results.append(jsonl_item)
    
    # Ensure output dir exists
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save CSV
    df = pd.DataFrame(results)
    csv_file = output_dir / f"{model_name}_{name}_predictions.csv"
    df.to_csv(csv_file, index=False)
    print(f"Saved {name} CSV predictions to {csv_file}")
    
    # Save JSONL
    jsonl_file = output_dir / f"{model_name}_{name}_results.jsonl"
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for item in jsonl_results:
            f.write(json.dumps(item) + "\n")
    print(f"Saved {name} JSONL submission to {jsonl_file}")



def train(args):
    """
    Main training function callable from other scripts.
    args: Namespace or dict with keys mirroring the argparse arguments.
    """
    # Ensure args is an object with attributes if passed as dict
    if isinstance(args, dict):
        class Args:
            pass
        for k, v in args.items():
            setattr(Args, k, v)
        args = Args()
        
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    device = config["training"]["device"]
    
    # Dynamic Naming Logic
    if not args.output:
        data_path = Path(config["training"]["train_data"])
        dataset_name = data_path.stem
        arch_mode = config["model"].get("architecture_mode", "concatenation")
        freeze = config["model"].get("freeze_encoder", False)
        
        model_name = f"model_{dataset_name}_{arch_mode}_frz{freeze}"
        checkpoint_path = f"{model_name}.pt"
        config_dump_path = f"{model_name}.txt"
        
        config["training"]["checkpoint_path"] = checkpoint_path
        
        # Save config dump
        with open(config_dump_path, "w") as f:
            yaml.dump(config, f)
        print(f"Config saved to {config_dump_path}")
        print(f"Checkpoint will be saved to {checkpoint_path}")
    
    # Determine model_name and save_dir from output path
    # output argument is expected to be e.g. checkpoints/exp_name.pt
    ckpt_path_input = Path(args.output or config["training"]["checkpoint_path"])
    experiment_name = ckpt_path_input.stem
    # Create a specific subfolder for this experiment
    experiment_dir = ckpt_path_input.parent / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Experiment results will be saved to: {experiment_dir}")
    
    # Setup training log file
    log_file_path = experiment_dir / "train_log.txt"
    log_file = open(log_file_path, "w", encoding="utf-8")
    
    def log_print(msg):
        """Print to both console and log file"""
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()
    
    log_print(f"Training log for experiment: {experiment_name}")
    log_print(f"Log file: {log_file_path}")
    log_print("="*60)
    
    # Update paths
    best_model_path = experiment_dir / "best_model.pt"
    
    # Create a temporary dataset to get the category_map
    from transformers import AutoTokenizer
    temp_tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])
    temp_dataset = GenderStereotypeDataset(
        config["training"]["train_data"],
        temp_tokenizer,
        max_length=config["training"]["max_length"]
    )
    
    # Create model with category_map from dataset
    model = MultiHeadRobertaEncoder(config, category_map=temp_dataset.category_map).to(device)
    
    # Load checkpoint if specified
    if args.load_checkpoint:
        print(f"Loading weights from {args.load_checkpoint}...")
        checkpoint = torch.load(args.load_checkpoint, map_location=device, weights_only=False)
        
        model_dict = model.state_dict()
        pretrained_dict = checkpoint["model_state_dict"]
        
        filtered_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
        print(f"Loaded {len(filtered_dict)}/{len(model_dict)} layers.")
    
    # Use the actual dataset with the model's tokenizer
    full_dataset = GenderStereotypeDataset(
        config["training"]["train_data"],
        model.tokenizer,
        max_length=config["training"]["max_length"],
        architecture_mode=config["model"].get("architecture_mode", "concatenation"),
        comment_field=config.get("comment_field", "llm_comment"),
        synthetic_jsonl_path=config["training"].get("synthetic_data"),
        synthetic_ratio=config["training"].get("synthetic_ratio", 0.0)
    )
    
    # Split into train/val/test (70/10/20) or user-defined val split
    val_ratio = args.val_split if args.val_split > 0 else 0.3  # Default to 30% val if not specified
    if val_ratio > 0:
        val_size = int(len(full_dataset) * val_ratio)
        train_size = len(full_dataset) - val_size
        
        train_ratio = 1.0 - val_ratio
        
        print(f"Using split: {train_ratio*100:.1f}% Train, {val_ratio*100:.1f}% Val")
        
        train_dataset, val_dataset, test_dataset_dummy = full_dataset.train_val_test_split(
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=0.0, 
            stratify_by="category",
            random_seed=42
        )
    else:
        train_dataset = full_dataset
        val_dataset = None

    # Prepare optimizer with weight decay fix
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    
    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=config["training"]["learning_rate"]
    )
    
    # Step 3: Compute class weights if requested
    class_weights = None
    
    if config["tasks"]["classification"]["enabled"] and config["tasks"]["classification"].get("use_class_weights", False):
        # Extract all training labels
        train_labels = []
        for i in range(len(train_dataset)):
            sample = train_dataset[i]
            category = sample["category"]
            # Handle both tensor and int types
            if hasattr(category, 'item'):
                train_labels.append(category.item())
            else:
                train_labels.append(int(category))
        
        # Compute class distribution
        class_counts = np.bincount(train_labels, minlength=7)  # 7 classes
        
        # Compute inverse frequency weights (more weight to rare classes)
        # Avoid division by zero
        class_counts_safe = np.maximum(class_counts, 1)
        class_weights_np = 1.0 / class_counts_safe
        
        # Normalize to sum to num_classes (optional, but keeps loss scale similar)
        class_weights_np = class_weights_np * len(class_weights_np) / class_weights_np.sum()
        
        class_weights = torch.FloatTensor(class_weights_np).to(device)
        
        print(f"\nClass distribution: {class_counts}")
        print(f"Computed Class weights: {class_weights_np.round(3)}")
        print(f"Using CrossEntropyLoss with Class Weights\n")
    else:
        print("\nUsing standard CrossEntropyLoss (no weights)\n")
    
    # Create DataLoaders (Standard Shuffle)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=0
    )

    # Add Scheduler (Must be after train_loader is defined)
    from transformers import get_linear_schedule_with_warmup
    total_steps = len(train_loader) * config["training"]["num_epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0
    ) if val_dataset else None
    
    log_print(f"Device: {device}")
    log_print("")
    
    best_val_loss = float('inf')
    best_val_f1 = -1.0
    patience = config["training"].get("patience", 10)
    patience_counter = 0
    
    for epoch in range(config["training"]["num_epochs"]):
        # Use CrossEntropyLoss during training (weighted if configured)
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, optimizer, device, config, class_weights, scheduler=scheduler)
        
        log_print(f"Epoch {epoch+1}/{config['training']['num_epochs']}")
        log_print(f"  Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f}")
        
        # Periodic checkpoint saving (every 3 epochs and last epoch)
        if (epoch + 1) % 5 == 0 or (epoch + 1) == config['training']['num_epochs']:
            periodic_path = experiment_dir / f"checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": config,
                "epoch": epoch + 1,
                "optimizer": optimizer.state_dict()
            }, periodic_path)
            log_print(f"  Saved periodic checkpoint to {periodic_path}")
        
        if val_loader is not None:
            val_loss, val_acc, val_f1, pred_dist, label_dist = evaluate(model, val_loader, device, config)
            log_print(f"  Val   Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")
            
            # Debug: Show prediction distribution
            if pred_dist is not None:
                log_print(f"  [DEBUG] Predictions: {pred_dist} | Labels: {label_dist}")
            
            # Use F1 for early stopping
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_loss = val_loss
                patience_counter = 0
                log_print(f"  New best validation F1!")
                
                # Save best model
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch + 1
                }, best_model_path)
                log_print(f"  Best model saved to {best_model_path}")
            else:
                patience_counter += 1
                log_print(f"  No improvement. Patience: {patience_counter}/{patience}")
                
            if patience_counter >= patience:
                if args.two_stage and not model.encoder.embeddings.word_embeddings.weight.requires_grad:
                    log_print(f"Early stopping triggered in Stage 2 after {epoch+1} epochs.")
                    break
                elif args.two_stage:
                    log_print(f"\nStage 1 (Joint Training) complete at epoch {epoch+1}. Switching to Stage 2 (Comment-only).")
                    
                    # Reload best model before freezing
                    if best_model_path.exists():
                        log_print(f"Loading best model from {best_model_path} for Stage 2...")
                        checkpoint = torch.load(best_model_path, weights_only=False)
                        model.load_state_dict(checkpoint["model_state_dict"])
                    
                    log_print("Freezing main encoder...")
                    for param in model.encoder.parameters():
                        param.requires_grad = False
                    
                    if hasattr(model, "comment_encoder"):
                        log_print("Ensuring comment encoder is trainable...")
                        for param in model.comment_encoder.parameters():
                            param.requires_grad = True
                    
                    patience_counter = 0
                    best_val_f1 = -1.0
                    
                    # Update paths for Stage 2
                    # Create a stage2 subfolder or just separate files?
                    # Let's keep it simple: separate subfolder or renamed files within same folder?
                    # User requested experiment-specific folder. 
                    # Stage 2 is effectively a continuation.
                    # Let's start a new 'stage2' subfolder inside the experiment dir
                    stage2_dir = experiment_dir / "stage2"
                    stage2_dir.mkdir(parents=True, exist_ok=True)
                    experiment_dir = stage2_dir 
                    best_model_path = experiment_dir / "best_model.pt"
                        
                    log_print(f"Stage 2 checkpoints will be saved to: {experiment_dir}")
                    log_print("Resuming training with frozen text encoder...\n")
                else:
                    log_print(f"Early stopping triggered after {epoch+1} epochs.")
                    break
        else:
            # Evaluate on training set
            eval_loss, accuracy, f1, _, _ = evaluate(model, train_loader, device, config)
            log_print(f"  Eval Loss: {eval_loss:.4f}")
            log_print(f"  Accuracy: {accuracy:.4f}")
    
    log_print("")
    log_print("="*60)
    log_print("Training complete!")
    log_print("="*60)
    
    # Save predictions for Validation set
    if val_loader is not None:
        log_print("Saving validation predictions...")
        # Reload best model for prediction
        if best_model_path.exists():
            log_print(f"Loading best model from {best_model_path}...")
            checkpoint = torch.load(best_model_path, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            
        save_predictions_combined(model, val_loader, device, config, full_dataset, "val", experiment_dir, experiment_name)
    
    
    # Automatic test set evaluation
    test_file_path = Path(args.test_data) if args.test_data else Path("data/test_data/test_set_blank.jsonl")
    if test_file_path.exists():
        log_print(f"\n{'='*60}")
        log_print("AUTOMATIC TEST SET EVALUATION")
        log_print(f"{'='*60}")
        log_print(f"Found test set: {test_file_path}")
        log_print("Loading test set with training vocabularies...")
        
        official_test_dataset = GenderStereotypeDataset(
            str(test_file_path),
            model.tokenizer,
            max_length=config["training"]["max_length"],
            architecture_mode=config["model"].get("architecture_mode", "concatenation"),
            comment_field=config.get("comment_field", "llm_comment"),
            return_metadata=True,
            pos_vocab=full_dataset.pos_vocab,
            srl_vocab=full_dataset.srl_vocab,
            freeze_vocab=True
        )
        
        official_test_loader = DataLoader(
            official_test_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=0
        )
        
        log_print(f"Loaded {len(official_test_dataset)} test samples.")
        log_print("Generating test submission files...")
        
        save_predictions_combined(model, official_test_loader, device, config, official_test_dataset, "testsub", experiment_dir, experiment_name)
        
        log_print(f"{'='*60}")
        log_print(f"Test evaluation complete!")
        log_print(f"{'='*60}\n")
    else:
        log_print(f"\nNote: No test set found at {test_file_path}. Skipping automatic test evaluation.")
    
    # Close log file
    log_file.close()
    print(f"\nTraining log saved to: {log_file_path}")

def main():
    parser = argparse.ArgumentParser(description="Train gender stereotype model")
    parser.add_argument("--config", type=str, default="config.yaml", 
                        help="Path to config file")
    parser.add_argument("--val-split", type=float, default=0.0,
                        help="Validation split ratio (0 = no validation)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for model checkpoint")
    parser.add_argument("--load-checkpoint", type=str, default=None,
                        help="Path to checkpoint to load weights from")
    parser.add_argument("--two-stage", action="store_true",
                        help="Enable two-stage training (Joint -> Comment-only)")
    parser.add_argument("--test-split", type=float, default=0.0,
                        help="Test split ratio (default: 0.0)")
    parser.add_argument("--test-data", type=str, default=None,
                        help="Path to external test data")
    
    args = parser.parse_args()
    train(args)

if __name__ == "__main__":
    main()

