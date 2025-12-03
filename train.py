import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from nn import MultiHeadRobertaEncoder
from dataset import GenderStereotypeDataset


def train_epoch(model, dataloader, optimizer, device, config):
    model.train()
    total_loss = 0
    
    tasks = config["tasks"]
    
    for batch in dataloader:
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
            cls_loss = nn.CrossEntropyLoss()(
                outputs["classification"],
                category_labels
            )
            loss += cls_loss
        
        if tasks["regression"]["enabled"]:
            score_labels = batch["score"].to(device).unsqueeze(1).float()
            reg_loss = nn.MSELoss()(outputs["regression"], score_labels)
            loss += reg_loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device, config):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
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
                cls_loss = nn.CrossEntropyLoss()(
                    outputs["classification"],
                    category_labels
                )
                loss += cls_loss
                
                preds = outputs["classification"].argmax(dim=1)
                correct += (preds == category_labels).sum().item()
                total += len(category_labels)
            
            if tasks["regression"]["enabled"]:
                score_labels = batch["score"].to(device).unsqueeze(1).float()
                reg_loss = nn.MSELoss()(outputs["regression"], score_labels)
                loss += reg_loss
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total if total > 0 else 0
    
    return avg_loss, accuracy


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
    
    args = parser.parse_args()
    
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
        checkpoint = torch.load(args.load_checkpoint, map_location=device)
        
        # Handle potential mismatch if architecture changed (e.g. single -> dual)
        # We only want to load the encoder weights if we are in dual mode but checkpoint was single
        model_dict = model.state_dict()
        pretrained_dict = checkpoint["model_state_dict"]
        
        # Filter out unnecessary keys or mismatched shapes
        filtered_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        
        # If switching from single to dual, we might want to initialize the comment_encoder with the main encoder weights
        # But for now, let's just load what matches.
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
        print(f"Loaded {len(filtered_dict)}/{len(model_dict)} layers.")
    
    # Use the actual dataset with the model's tokenizer
    full_dataset = GenderStereotypeDataset(
        config["training"]["train_data"],
        model.tokenizer,
        max_length=config["training"]["max_length"],
        architecture_mode=config["model"].get("architecture_mode", "concatenation"),
        comment_field=config.get("comment_field", "llm_comment")
    )
    
    # Split into train/val/test (70/10/20) or use custom split
    if args.val_split > 0:
        # Custom split (for backward compatibility)
        val_size = int(len(full_dataset) * args.val_split)
        train_size = len(full_dataset) - val_size
        from torch.utils.data import random_split
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        test_dataset = None
        
        print(f"Custom dataset split: {train_size} train, {val_size} validation")
    else:
        # Use default 70/10/20 split with stratification
        train_dataset, val_dataset, test_dataset = full_dataset.train_val_test_split(
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.2,
            stratify_by="category",
            random_seed=42
        )
    
    # Create DataLoaders
    # IMPORTANT: shuffle=True means PyTorch will reshuffle at EACH epoch automatically!
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,  # Reshuffles every epoch
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,  # No shuffling for validation
        num_workers=0
    ) if val_dataset else None
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,  # No shuffling for test
        num_workers=0
    ) if test_dataset else None
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )
    
    print(f"Device: {device}")
    
    best_val_loss = float('inf')
    patience = config["training"].get("patience", 10)
    patience_counter = 0
    
    for epoch in range(config["training"]["num_epochs"]):
        train_loss = train_epoch(model, train_loader, optimizer, device, config)
        
        print(f"Epoch {epoch+1}/{config['training']['num_epochs']}")
        print(f"  Train Loss: {train_loss:.4f}")
        
        if val_loader is not None:
            val_loss, val_accuracy = evaluate(model, val_loader, device, config)
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val Accuracy: {val_accuracy:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                print(f"  New best validation loss!")
                
                # Save best model
                save_path = Path(args.output or config["training"]["checkpoint_path"])
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": config
                }, save_path)
                print(f"  Model saved to {save_path}")
            else:
                patience_counter += 1
                print(f"  No improvement. Patience: {patience_counter}/{patience}")
                
            if patience_counter >= patience:
                if args.two_stage and not model.encoder.embeddings.word_embeddings.weight.requires_grad:
                    # Already in stage 2 (frozen), so stop completely
                    print(f"Early stopping triggered in Stage 2 after {epoch+1} epochs.")
                    break
                elif args.two_stage:
                    # Stage 1 complete, switch to Stage 2
                    print(f"\nStage 1 (Joint Training) complete at epoch {epoch+1}. Switching to Stage 2 (Comment-only).")
                    print("Freezing main encoder...")
                    
                    # Freeze main encoder
                    for param in model.encoder.parameters():
                        param.requires_grad = False
                    
                    # Ensure comment encoder is trainable (should be already, but good to be safe)
                    if hasattr(model, "comment_encoder"):
                        print("Ensuring comment encoder is trainable...")
                        for param in model.comment_encoder.parameters():
                            param.requires_grad = True
                    
                    # Reset patience for Stage 2
                    patience_counter = 0
                    best_val_loss = float('inf') # Reset best loss to track improvement in new phase
                    
                    # Update checkpoint path for Stage 2
                    if args.output:
                        new_path = Path(args.output)
                        args.output = str(new_path.with_name(f"{new_path.stem}_stage2{new_path.suffix}"))
                        print(f"Stage 2 checkpoints will be saved to: {args.output}")
                    else:
                        current_path = Path(config["training"]["checkpoint_path"])
                        new_path = current_path.with_name(f"{current_path.stem}_stage2{current_path.suffix}")
                        config["training"]["checkpoint_path"] = str(new_path)
                        print(f"Stage 2 checkpoints will be saved to: {new_path}")

                    # IMPORTANT: We do NOT reset the optimizer, as requested.
                    # However, since we froze parameters, we might want to update the optimizer's param_groups
                    # to stop updating the frozen params. But standard AdamW might just ignore zero grads.
                    # A cleaner way is to filter the param groups, but keeping it simple as requested:
                    # "do not terminate the model as this will reset the accumulate gradient informations"
                    
                    print("Resuming training with frozen text encoder...\n")
                else:
                    print(f"Early stopping triggered after {epoch+1} epochs.")
                    break
        else:
            # Evaluate on training set
            eval_loss, accuracy = evaluate(model, train_loader, device, config)
            print(f"  Eval Loss: {eval_loss:.4f}")
            print(f"  Accuracy: {accuracy:.4f}")
    


if __name__ == "__main__":
    main()
