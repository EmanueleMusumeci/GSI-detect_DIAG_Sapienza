import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class MultiHeadRobertaEncoder(nn.Module):
    def __init__(self, config: dict, category_map=None):
        """
        Args:
            config: Configuration dictionary
            category_map: Optional category mapping from dataset. If provided, 
                         num_classes is automatically determined. If None, uses
                         a default mapping or falls back to config.
        """
        super().__init__()
        model_name = config["model"]["name"]
        self.encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Set up category mapping
        if category_map is None:
            # Default category map (same as in GenderStereotypeDataset)
            category_map = {
                "role": 0, 
                "personality": 1, 
                "competence": 2,
                "physical": 3, 
                "sexual": 4, 
                "relational": 5, 
                "no": -1
            }
        
        self.category_map = category_map
        # Calculate num_classes from category_map
        self.num_classes = len(category_map)
        
        self.architecture_mode = config["model"].get("architecture_mode", "concatenation")
        
        if self.architecture_mode == "dual_encoder":
            self.comment_encoder = AutoModel.from_pretrained(model_name)
        else:
            self.comment_encoder = None
            
        if config["model"]["freeze_encoder"]:
            for param in self.encoder.parameters():
                param.requires_grad = False
            if self.comment_encoder:
                for param in self.comment_encoder.parameters():
                    param.requires_grad = False
        
        # Handle specific comment encoder freezing if requested
        if self.comment_encoder and config["model"].get("freeze_comment_encoder", False):
            for param in self.comment_encoder.parameters():
                param.requires_grad = False
        
        # Get encoder hidden size
        encoder_size = config["model"].get("encoder_hidden_size")
        if encoder_size is None:
            encoder_size = self.encoder.config.hidden_size
            
        if self.architecture_mode == "dual_encoder":
            encoder_size *= 2
        
        dropout = config["model"]["dropout"]
        
        # Build shared MLP if enabled
        self.shared_mlp = None
        mlp_config = config["model"].get("shared_mlp", {})
        if mlp_config.get("enabled", False):
            hidden_sizes = mlp_config.get("hidden_sizes", [256, 256])
            layers = []
            input_size = encoder_size
            
            for hidden_size in hidden_sizes:
                layers.extend([
                    nn.Linear(input_size, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                input_size = hidden_size
            
            self.shared_mlp = nn.Sequential(*layers)
            encoder_size = hidden_sizes[-1]  # Output size is last hidden size
        else:
            encoder_size = self.encoder.config.hidden_size
        
        # Build task heads
        self.heads = nn.ModuleDict()
        tasks = config["tasks"]
        
        if tasks["classification"]["enabled"]:
            # Use num_classes from category_map instead of config
            self.heads["classification"] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(encoder_size, tasks["classification"]["hidden_dim"]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(tasks["classification"]["hidden_dim"], self.num_classes)
            )
        
        if tasks["regression"]["enabled"]:
            self.heads["regression"] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(encoder_size, tasks["regression"]["hidden_dim"]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(tasks["regression"]["hidden_dim"], tasks["regression"]["output_dim"]),
                nn.Sigmoid()
            )
        
        if tasks["sentiment"]["enabled"]:
            self.heads["sentiment"] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(encoder_size, tasks["sentiment"]["hidden_dim"]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(tasks["sentiment"]["hidden_dim"], tasks["sentiment"]["num_classes"])
            )
        
        if tasks["toxicity"]["enabled"]:
            self.heads["toxicity"] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(encoder_size, tasks["toxicity"]["hidden_dim"]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(tasks["toxicity"]["hidden_dim"], tasks["toxicity"]["output_dim"]),
                nn.Sigmoid()
            )
    
    def forward(self, input_ids, attention_mask, input_ids_comment=None, attention_mask_comment=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        if self.architecture_mode == "dual_encoder":
            if input_ids_comment is None or attention_mask_comment is None:
                raise ValueError("Dual encoder mode requires comment inputs")
                
            comment_outputs = self.comment_encoder(
                input_ids=input_ids_comment, 
                attention_mask=attention_mask_comment
            )
            pooled_comment = comment_outputs.last_hidden_state[:, 0, :]
            
            # Concatenate embeddings
            pooled = torch.cat([pooled, pooled_comment], dim=1)
        
        # Apply shared MLP if enabled
        if self.shared_mlp is not None:
            pooled = self.shared_mlp(pooled)
        
        results = {}
        for task_name, head in self.heads.items():
            results[task_name] = head(pooled)
        
        return results
    
    def encode_text(self, texts, max_length=128, device="cuda"):
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        return {k: v.to(device) for k, v in encoded.items()}
