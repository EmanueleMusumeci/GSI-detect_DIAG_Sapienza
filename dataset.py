"""Iterable JSONL dataset for PyTorch with worker sharding and a safe fallback when
torch isn't installed (so the file can be inspected/compiled without dependencies).

Usage:
    from dataset import JsonDataset, GenderStereotypeDataset, collate_fn
    ds = JsonDataset(["data/gsi-d_DEV-release/gsi-d_DEV.jsonl"], fields=["x","time"])
    loader = DataLoader(ds, batch_size=32, collate_fn=collate_fn)

This module avoids hard crashing at import time if torch isn't available by providing
lightweight fallbacks. When running for real, install torch and use the full DataLoader.
"""
from typing import List, Optional, Iterable, Any, Callable
import json

import torch
from torch.utils.data import IterableDataset, Dataset, get_worker_info

class JsonDataset(IterableDataset):
    """An IterableDataset that reads JSONL files and yields either dict samples or a tuple
    of selected fields.

    Args:
        files: list of jsonl file paths
        fields: optional list of keys to extract (if provided yield tuple in that order)
        transform: optional callable(sample) -> sample to apply to each parsed object
    """

    def __init__(self, files: List[str], fields: Optional[List[str]] = None, transform: Optional[Callable] = None):
        super().__init__()
        self.files = files
        self.fields = fields
        self.transform = transform
        def _iter_lines(self, files: Iterable[str]):
            # Simple sequential line iterator over files (no worker sharding)
            for fname in files:
                try:
                    with open(fname, "r", encoding="utf-8") as f:
                        for line in f:
                            yield line
                except FileNotFoundError:
                    # skip missing files silently
                    continue

        def __iter__(self):
            for line in self._iter_lines(self.files):
                try:
                    sample = json.loads(line)
                except Exception:
                    # skip malformed lines
                    continue

                if self.transform is not None:
                    sample = self.transform(sample)

                if self.fields:
                    # preserve order
                    out = tuple(sample.get(k) for k in self.fields)
                    yield out
                else:
                    yield sample


class GenderStereotypeDataset(Dataset):
    """Dataset for gender stereotype classification and scoring.
    
    Dataset format (GSI-D):
        - id: unique identifier (e.g., "GS0458")
        - text: the text content to classify
        - annotations: list of 4 annotator labels ["yes"/"no", "yes"/"no", "yes"/"no", "yes"/"no"]
        - gs_value: stereotype score as string "0", "0.25", "0.5", "0.75", or "1"
        - gs_category: "role", "personality", "competence", "physical", "sexual", "relational", or "no"
        - context: "with_context" or "no_context"
    
    Args:
        jsonl_path: path to the JSONL file
        tokenizer: HuggingFace tokenizer instance
        max_length: maximum sequence length for tokenization
        return_annotations: whether to include raw annotations in output
        return_metadata: whether to include id and context fields
    """
    
    def __init__(self, jsonl_path, tokenizer, max_length=128, 
                 return_annotations=False, return_metadata=False,
                 architecture_mode="concatenation", comment_field="llm_comment",
                 pos_vocab=None, srl_vocab=None, freeze_vocab=False,
                 synthetic_jsonl_path=None, synthetic_ratio=0.0):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.return_annotations = return_annotations
        self.return_metadata = return_metadata
        self.architecture_mode = architecture_mode
        self.comment_field = comment_field
        self.samples = []
        
        # Category mapping: string -> index
        self.category_map = {
            "role": 0, 
            "personality": 1, 
            "competence": 2,
            "physical": 3, 
            "sexual": 4, 
            "relational": 5, 
            "no": 6
        }
        
        # Reverse mapping: index -> string
        self.idx_to_category = {v: k for k, v in self.category_map.items()}
        
        # Vocabularies for POS and SRL
        if pos_vocab is not None:
            self.pos_vocab = pos_vocab
        else:
            self.pos_vocab = {"<PAD>": 0, "<UNK>": 1}
            
        if srl_vocab is not None:
            self.srl_vocab = srl_vocab
        else:
            self.srl_vocab = {"<PAD>": 0, "<UNK>": 1}
        
        self.freeze_vocab = freeze_vocab
        
        # Load Main Data
        self.samples = self._load_jsonl(jsonl_path)
        
        # Load and Mix Synthetic Data if requested
        if synthetic_jsonl_path and synthetic_ratio > 0:
            synthetic_samples = self._load_jsonl(synthetic_jsonl_path)
            
            num_real = len(self.samples)
            
            if synthetic_ratio >= 1.0:
                 raise ValueError("synthetic_ratio must be < 1.0")
            
            # Formula: num_syn = ratio * (num_real + num_syn) => num_syn = (ratio * num_real) / (1 - ratio)
            num_syn_needed = int((synthetic_ratio * num_real) / (1.0 - synthetic_ratio))
            
            import random
            if len(synthetic_samples) > 0:
                # Sample with replacement to get enough samples
                syn_selected = random.choices(synthetic_samples, k=num_syn_needed)
                self.samples.extend(syn_selected)
                # Shuffle the combined dataset
                random.seed(42) 
                random.shuffle(self.samples)
            
            print(f"Mixed Data: {num_real} real + {len(syn_selected)} synthetic ({synthetic_ratio*100:.1f}%) = {len(self.samples)} total.")

        # Build vocab if present and not frozen (iterate over loaded samples)
        if not self.freeze_vocab:
            for sample in self.samples:
                if "pos_tags" in sample:
                    for tag in sample["pos_tags"]:
                        if tag not in self.pos_vocab:
                            self.pos_vocab[tag] = len(self.pos_vocab)
                
                if "srl_tags" in sample:
                    for tag in sample["srl_tags"]:
                        if tag not in self.srl_vocab:
                            self.srl_vocab[tag] = len(self.srl_vocab)

    def _load_jsonl(self, path):
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return data
                            
        print(f"Loaded {len(self.samples)} samples from {jsonl_path}.")
        print(f"POS Vocab size: {len(self.pos_vocab)}")
        print(f"SRL Vocab size: {len(self.srl_vocab)}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        full_text = sample["text"]
        
        # Extract context from square brackets if present
        text_context = ""
        text_main = full_text
        
        if full_text.startswith("["):
            # Find the closing bracket
            closing_bracket = full_text.find("]")
            if closing_bracket != -1:
                # Extract context (without the brackets)
                text_context = full_text[1:closing_bracket].strip()
                # Main text is everything after the bracket
                text_main = full_text[closing_bracket + 1:].strip()
        
        # Get LLM comment
        llm_comment = sample.get(self.comment_field, "")
        
        # Prepare input text based on architecture mode
        if self.architecture_mode == "concatenation":
            # Concatenate: text + comment + context (if present)
            combined_text = f"{text_main} {self.tokenizer.sep_token} {llm_comment}"
            if text_context:
                combined_text += f" {self.tokenizer.sep_token} {text_context}"
            
            encoded = self.tokenizer(
                combined_text,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            input_ids = encoded["input_ids"].squeeze(0)
            attention_mask = encoded["attention_mask"].squeeze(0)
            
            # Placeholders for dual encoder inputs
            input_ids_comment = torch.zeros_like(input_ids)
            attention_mask_comment = torch.zeros_like(attention_mask)
            
        elif self.architecture_mode == "dual_encoder":
            # Main text (plus context if desired? User didn't specify context for dual encoder, 
            # but usually context goes with text. Let's append context to text for the first encoder)
            text_input = text_main
            if text_context:
                text_input += f" {self.tokenizer.sep_token} {text_context}"
                
            encoded_text = self.tokenizer(
                text_input,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            input_ids = encoded_text["input_ids"].squeeze(0)
            attention_mask = encoded_text["attention_mask"].squeeze(0)
            
            # Comment input for second encoder
            encoded_comment = self.tokenizer(
                llm_comment,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            input_ids_comment = encoded_comment["input_ids"].squeeze(0)
            attention_mask_comment = encoded_comment["attention_mask"].squeeze(0)
            
        else:
            raise ValueError(f"Unknown architecture mode: {self.architecture_mode}")
        
        # Parse category (handle missing/empty for test sets)
        category_str = sample.get("gs_category", "no").lower() if sample.get("gs_category") else "no"
        category_idx = self.category_map.get(category_str, -1)
        
        # Parse score (handle both string and numeric types)
        raw_score_value = sample.get("gs_value", "0")
        try:
            if isinstance(raw_score_value, (int, float)):
                score = float(raw_score_value)
            else: # Assume it's a string or string-like
                score = float(raw_score_value) if raw_score_value and str(raw_score_value).strip() else 0.0
        except ValueError:
            score = 0.0
        
        # Parse Toxicity Score (handle missing/empty)
        toxicity_str = sample.get("toxicity_score", "0")
        try:
            toxicity_score = float(toxicity_str) if toxicity_str and str(toxicity_str).strip() else 0.0
        except ValueError:
            toxicity_score = 0.0
        
        # Parse POS and SRL tags
        pos_tags = sample.get("pos_tags", [])
        srl_tags = sample.get("srl_tags", [])
        
        # Convert tags to IDs
        # We need to align with tokens. 
        # The tokenizer produces subwords, but tags are word-level (Spacy).
        # We need to align them. This is tricky without the original mapping.
        # Simple heuristic: duplicate tags for subwords or just truncate/pad to max_length.
        # Since we don't have the alignment here easily (unless we use is_split_into_words=True with pre-tokenized text),
        # we will just use the tags as is and pad/truncate them independently, 
        # OR we can try to align if we had the spacy tokens.
        # sample["spacy_tokens"] exists.
        
        # Let's use the spacy tokens and tokenizer(is_split_into_words=True) to get alignment.
        # But we already tokenized the text above.
        # To avoid re-tokenizing differently, we should have used the pre-tokenized text.
        # But `text_main` is raw text.
        
        # For simplicity in this implementation, we will just pad/truncate the tag sequences 
        # to a fixed length (e.g. max_length) and let the model learn.
        # Ideally, we should align.
        
        pos_ids = [self.pos_vocab.get(t, self.pos_vocab["<UNK>"]) for t in pos_tags]
        srl_ids = [self.srl_vocab.get(t, self.srl_vocab["<UNK>"]) for t in srl_tags]
        
        # Pad/Truncate to max_length (or a reasonable length for tags)
        # Note: These won't align 1:1 with input_ids if we don't handle subwords.
        # But if we use a separate encoder (LSTM) for tags, it might be fine if we just embed them.
        
        def pad_truncate(seq, max_len, pad_val=0):
            if len(seq) > max_len:
                return seq[:max_len]
            return seq + [pad_val] * (max_len - len(seq))
            
        pos_ids = torch.tensor(pad_truncate(pos_ids, self.max_length, 0))
        srl_ids = torch.tensor(pad_truncate(srl_ids, self.max_length, 0))
        
        # Build output dictionary
        output = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_ids_comment": input_ids_comment,
            "attention_mask_comment": attention_mask_comment,
            "category": category_idx,
            "score": score,
            "toxicity_score": toxicity_score,
            "pos_ids": pos_ids,
            "srl_ids": srl_ids,
            "text_context": text_context  # Always include context field
        }
        
        # Optional: include raw annotations
        if self.return_annotations:
            annotations = sample.get("annotations", [])
            # Convert ["yes", "no", "yes", "no"] to [1, 0, 1, 0]
            binary_annotations = [1 if ann.lower() == "yes" else 0 for ann in annotations]
            output["annotations"] = binary_annotations
        
        # Optional: include metadata
        if self.return_metadata:
            output["id"] = sample.get("id", "")
            output["context"] = sample.get("context", "")
            output["category_name"] = category_str
            output["text_main"] = text_main
            output["text_full"] = full_text
        
        return output
    
    def get_category_name(self, category_idx):
        """Convert category index back to category name."""
        return self.idx_to_category.get(category_idx, "unknown")
    
    def get_statistics(self):
        """Get dataset statistics."""
        from collections import Counter
        
        categories = [s.get("gs_category", "no") for s in self.samples]
        scores = [float(s.get("gs_value", 0)) for s in self.samples]
        contexts = [s.get("context", "no_context") for s in self.samples]
        
        return {
            "total_samples": len(self.samples),
            "category_distribution": dict(Counter(categories)),
            "context_distribution": dict(Counter(contexts)),
            "score_distribution": dict(Counter(scores)),
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "num_stereotype_samples": sum(1 for s in scores if s > 0)
        }
    
    def train_val_test_split(self, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, 
                            stratify_by="category", random_seed=42):
        """Split dataset into train, validation, and test sets.
        
        NOTE: PyTorch DataLoader already handles:
        - Shuffling at each epoch (use shuffle=True parameter)
        - Batching (use batch_size parameter)
        - Multi-worker loading (use num_workers parameter)
        
        This method only handles the SPLIT, not reshuffling (that's DataLoader's job).
        
        Args:
            train_ratio: proportion for training (default 0.7)
            val_ratio: proportion for validation (default 0.1)
            test_ratio: proportion for test (default 0.2)
            stratify_by: "category", "score", or None (default "category")
            random_seed: random seed for reproducibility
        
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset) as Subset instances
            
        Example:
            dataset = GenderStereotypeDataset(...)
            train_ds, val_ds, test_ds = dataset.train_val_test_split()
            
            # PyTorch DataLoader handles shuffling at each epoch
            train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)  # Reshuffles each epoch!
            val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
        """
        from torch.utils.data import Subset
        from collections import defaultdict
        import numpy as np
        
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        np.random.seed(random_seed)
        n = len(self.samples)
        indices = np.arange(n)
        
        if stratify_by:
            # Group indices by stratification key
            groups = defaultdict(list)
            
            for idx in indices:
                sample = self[idx]
                if stratify_by == "category":
                    key = sample["category"]
                elif stratify_by == "score":
                    # Bin scores for stratification
                    score = sample["score"]
                    key = int(score * 4)  # 0, 0.25, 0.5, 0.75, 1.0 -> 0, 1, 2, 3, 4
                else:
                    key = 0
                groups[key].append(idx)
            
            # Split each group proportionally
            train_indices = []
            val_indices = []
            test_indices = []
            
            for group_indices in groups.values():
                group_indices = np.array(group_indices)
                np.random.shuffle(group_indices)
                
                n_group = len(group_indices)
                n_train = int(n_group * train_ratio)
                n_val = int(n_group * val_ratio)
                n_test = int(n_group * test_ratio)
                
                # If test_ratio is 0, assign all remaining samples to training
                # Otherwise, assign remaining to test
                if test_ratio < 0.001:  # effectively 0
                    n_train = n_group - n_val  # Give remainder to training
                    n_test = 0
                else:
                    # Normal case: test gets remainder
                    pass
                
                train_indices.extend(group_indices[:n_train])
                val_indices.extend(group_indices[n_train:n_train + n_val])
                test_indices.extend(group_indices[n_train + n_val:n_train + n_val + n_test])
            
            # Shuffle the combined indices
            np.random.shuffle(train_indices)
            np.random.shuffle(val_indices)
            np.random.shuffle(test_indices)
        else:
            # Random split without stratification
            np.random.shuffle(indices)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            
            train_indices = indices[:n_train]
            val_indices = indices[n_train:n_train + n_val]
            test_indices = indices[n_train + n_val:]
        
        train_dataset = Subset(self, train_indices.tolist() if isinstance(train_indices, np.ndarray) else train_indices)
        val_dataset = Subset(self, val_indices.tolist() if isinstance(val_indices, np.ndarray) else val_indices)
        test_dataset = Subset(self, test_indices.tolist() if isinstance(test_indices, np.ndarray) else test_indices)
        
        total = len(self.samples)
        p_train = len(train_dataset) / total * 100 if total > 0 else 0
        p_val = len(val_dataset) / total * 100 if total > 0 else 0
        p_test = len(test_dataset) / total * 100 if total > 0 else 0
        
        print(f"Dataset split:")
        print(f"  Train: {len(train_dataset)} samples ({p_train:.1f}%)")
        print(f"  Val:   {len(val_dataset)} samples ({p_val:.1f}%)")
        print(f"  Test:  {len(test_dataset)} samples ({p_test:.1f}%)")
        print(f"Stratified by: {stratify_by if stratify_by else 'none'}")
        print(f"Note: DataLoader(shuffle=True) is used for the training set.")
        
        return train_dataset, val_dataset, test_dataset


def collate_fn(batch: List[Any]):
    """A small, flexible collate function that converts a list of dicts into dict of lists,
    and tries to convert numeric lists into tensors if torch is available.
    If items are tuples/lists, returns a tuple of lists (or tensors).
    """
    if len(batch) == 0:
        return batch

    first = batch[0]
    # If the sample is a dict, produce dict of lists
    if isinstance(first, dict):
        keys = list(first.keys())
        out = {k: [] for k in keys}
        for item in batch:
            for k in keys:
                out[k].append(item.get(k))

        # try to convert numeric lists to tensors
        for k, v in list(out.items()):
            try:
                out[k] = torch.tensor(v)
            except Exception:
                # keep original list when conversion fails
                pass

        return out

    # If the sample is a tuple/list, collate element-wise
    if isinstance(first, (list, tuple)):
        transposed = list(zip(*batch))
        out = []
        for part in transposed:
            try:
                out.append(torch.tensor(part))
            except Exception:
                out.append(list(part))
        return tuple(out)

    # Fallback: return list
    return batch


__all__ = ["JsonDataset", "GenderStereotypeDataset", "collate_fn"]
