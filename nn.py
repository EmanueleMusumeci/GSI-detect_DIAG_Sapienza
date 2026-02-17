import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class FeatureEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, use_lstm=False, hidden_dim=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.use_lstm = use_lstm
        if use_lstm:
            self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
            self.output_dim = hidden_dim
        else:
            self.output_dim = embed_dim
            
    def forward(self, x):
        embedded = self.embedding(x) # [batch, seq_len, dim]
        if self.use_lstm:
            _, (h_n, _) = self.lstm(embedded)
            return h_n[-1] # [batch, hidden_dim]
        else:
            # Mean pooling ignoring padding (0)
            mask = (x != 0).unsqueeze(-1).float()
            sum_embeddings = (embedded * mask).sum(dim=1)
            count = mask.sum(dim=1).clamp(min=1)
            return sum_embeddings / count


class MultiHeadRobertaEncoder(nn.Module):
    def __init__(self, config: dict, category_map=None, pos_vocab_size=None, srl_vocab_size=None):
        """
        Args:
            config: Configuration dictionary
            category_map: Optional category mapping
            pos_vocab_size: Size of POS vocabulary
            srl_vocab_size: Size of SRL vocabulary
        """
        super().__init__()
        model_name = config["model"]["name"]
        self.encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Set up category mapping
        if category_map is None:
            category_map = {
                "role": 0, "personality": 1, "competence": 2,
                "physical": 3, "sexual": 4, "relational": 5, "no": -1
            }
        
        self.category_map = category_map
        self.num_classes = len(category_map)
        
        self.architecture_mode = config["model"].get("architecture_mode", "concatenation")
        
        if self.architecture_mode == "dual_encoder":
            self.comment_encoder = AutoModel.from_pretrained(model_name)
        else:
            self.comment_encoder = None
            
        # Freeze main encoder if requested
        if config["model"]["freeze_encoder"]:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Freeze comment encoder if requested (independent of main encoder)
        if self.comment_encoder and config["model"].get("freeze_comment_encoder", False):
            for param in self.comment_encoder.parameters():
                param.requires_grad = False
        
        # Get encoder hidden size
        encoder_size = config["model"].get("encoder_hidden_size")
        if encoder_size is None:
            encoder_size = self.encoder.config.hidden_size
            
        if self.architecture_mode == "dual_encoder":
            encoder_size *= 2
            
        # Feature Encoders (POS/SRL)
        self.feature_encoders = nn.ModuleDict()
        feat_config = config["model"].get("features", {})
        
        if feat_config.get("use_pos", False) and pos_vocab_size:
            self.feature_encoders["pos"] = FeatureEncoder(
                pos_vocab_size, 
                feat_config.get("embed_dim", 32),
                use_lstm=feat_config.get("use_lstm", False),
                hidden_dim=feat_config.get("lstm_hidden", 64)
            )
            encoder_size += self.feature_encoders["pos"].output_dim
            
        if feat_config.get("use_srl", False) and srl_vocab_size:
            self.feature_encoders["srl"] = FeatureEncoder(
                srl_vocab_size, 
                feat_config.get("embed_dim", 32),
                use_lstm=feat_config.get("use_lstm", False),
                hidden_dim=feat_config.get("lstm_hidden", 64)
            )
            encoder_size += self.feature_encoders["srl"].output_dim
        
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
            encoder_size = hidden_sizes[-1]
        
        # Build task heads
        self.heads = nn.ModuleDict()
        tasks = config["tasks"]
        
        if tasks["classification"]["enabled"]:
            # Classification head with better initialization to prevent collapse
            hidden_layer = nn.Linear(encoder_size, tasks["classification"]["hidden_dim"])
            output_layer = nn.Linear(tasks["classification"]["hidden_dim"], self.num_classes)
            
            # Initialize output layer with smaller weights and zero bias
            # This helps prevent the model from collapsing to a single class
            nn.init.xavier_uniform_(output_layer.weight, gain=0.1)
            nn.init.zeros_(output_layer.bias)
            
            self.heads["classification"] = nn.Sequential(
                nn.Dropout(dropout),
                hidden_layer,
                nn.ReLU(),
                nn.Dropout(dropout),
                output_layer
            )
        
        if tasks.get("regression", {}).get("enabled", False):
            reg_config = tasks["regression"]
            self.heads["regression"] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(encoder_size, reg_config["hidden_dim"]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(reg_config["hidden_dim"], reg_config["output_dim"]),
                nn.Sigmoid()
            )
        
        if tasks.get("toxicity", {}).get("enabled", False):
            tox_config = tasks["toxicity"]
            self.heads["toxicity"] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(encoder_size, tox_config["hidden_dim"]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(tox_config["hidden_dim"], tox_config["output_dim"]),
                nn.Sigmoid()
            )
    
    def forward(self, input_ids, attention_mask, input_ids_comment=None, attention_mask_comment=None, 
                pos_ids=None, srl_ids=None):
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
            pooled = torch.cat([pooled, pooled_comment], dim=1)
        
        # Add features
        if "pos" in self.feature_encoders and pos_ids is not None:
            pos_emb = self.feature_encoders["pos"](pos_ids)
            pooled = torch.cat([pooled, pos_emb], dim=1)
            
        if "srl" in self.feature_encoders and srl_ids is not None:
            srl_emb = self.feature_encoders["srl"](srl_ids)
            pooled = torch.cat([pooled, srl_emb], dim=1)
        
        # Apply shared MLP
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
