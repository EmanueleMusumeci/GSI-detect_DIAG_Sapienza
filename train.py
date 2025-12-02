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
    
    args = parser.parse_args()
    
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    device = config["training"]["device"]
    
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
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
        else:
            # Evaluate on training set
            eval_loss, accuracy = evaluate(model, train_loader, device, config)
            print(f"  Eval Loss: {eval_loss:.4f}")
            print(f"  Accuracy: {accuracy:.4f}")
    


if __name__ == "__main__":
    main()
