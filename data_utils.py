"""Data splitting utilities for training, validation, and cross-validation.

PyTorch's DataLoader provides:
- ✓ Shuffling (shuffle=True)
- ✓ Batching (batch_size parameter)
- ✓ Multi-worker loading (num_workers parameter)

This module adds:
- Train/validation/test splitting with stratification
- K-fold cross-validation
- Stratified splitting by category or score
"""
import torch
from torch.utils.data import Subset, DataLoader
import numpy as np
from typing import List, Tuple, Optional
from collections import defaultdict


def train_val_test_split(
    dataset, 
    train_ratio=0.7, 
    val_ratio=0.15, 
    test_ratio=0.15,
    stratify_by="category",
    random_seed=42
):
    """Split dataset into train, validation, and test sets with optional stratification.
    
    Args:
        dataset: PyTorch Dataset instance
        train_ratio: proportion for training (default 0.7)
        val_ratio: proportion for validation (default 0.15)
        test_ratio: proportion for test (default 0.15)
        stratify_by: "category", "score", "none", or None (default "category")
        random_seed: random seed for reproducibility
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset) as Subset instances
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    np.random.seed(random_seed)
    n = len(dataset)
    indices = np.arange(n)
    
    if stratify_by and stratify_by != "none":
        # Group indices by stratification key
        groups = defaultdict(list)
        
        for idx in indices:
            sample = dataset[idx]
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
            
            train_indices.extend(group_indices[:n_train])
            val_indices.extend(group_indices[n_train:n_train + n_val])
            test_indices.extend(group_indices[n_train + n_val:])
        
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
    
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    print(f"Dataset split: {len(train_dataset)} train, "
          f"{len(val_dataset)} val, {len(test_dataset)} test")
    
    return train_dataset, val_dataset, test_dataset


def train_val_split(
    dataset,
    val_ratio=0.2,
    stratify_by="category",
    random_seed=42
):
    """Split dataset into train and validation sets.
    
    Args:
        dataset: PyTorch Dataset instance
        val_ratio: proportion for validation (default 0.2)
        stratify_by: "category", "score", "none", or None
        random_seed: random seed for reproducibility
    
    Returns:
        Tuple of (train_dataset, val_dataset) as Subset instances
    """
    train_dataset, val_dataset, _ = train_val_test_split(
        dataset,
        train_ratio=1.0 - val_ratio,
        val_ratio=val_ratio,
        test_ratio=0.0,
        stratify_by=stratify_by,
        random_seed=random_seed
    )
    
    return train_dataset, val_dataset


class KFoldCV:
    """K-Fold Cross-Validation iterator.
    
    Usage:
        kfold = KFoldCV(dataset, n_folds=5)
        for fold, (train_ds, val_ds) in enumerate(kfold.split()):
            # Train model on train_ds, validate on val_ds
            ...
    """
    
    def __init__(self, dataset, n_folds=5, stratify_by="category", random_seed=42):
        """
        Args:
            dataset: PyTorch Dataset instance
            n_folds: number of folds (default 5)
            stratify_by: "category", "score", "none", or None
            random_seed: random seed for reproducibility
        """
        self.dataset = dataset
        self.n_folds = n_folds
        self.stratify_by = stratify_by
        self.random_seed = random_seed
        self.n = len(dataset)
        
        # Prepare fold indices
        self._prepare_folds()
    
    def _prepare_folds(self):
        """Prepare indices for each fold."""
        np.random.seed(self.random_seed)
        indices = np.arange(self.n)
        
        if self.stratify_by and self.stratify_by != "none":
            # Group by stratification key
            groups = defaultdict(list)
            
            for idx in indices:
                sample = self.dataset[idx]
                if self.stratify_by == "category":
                    key = sample["category"]
                elif self.stratify_by == "score":
                    score = sample["score"]
                    key = int(score * 4)
                else:
                    key = 0
                groups[key].append(idx)
            
            # Create folds ensuring each fold has samples from each group
            self.fold_indices = [[] for _ in range(self.n_folds)]
            
            for group_indices in groups.values():
                group_indices = np.array(group_indices)
                np.random.shuffle(group_indices)
                
                # Distribute group samples across folds
                for i, idx in enumerate(group_indices):
                    fold_idx = i % self.n_folds
                    self.fold_indices[fold_idx].append(idx)
        else:
            # Random assignment to folds
            np.random.shuffle(indices)
            fold_size = self.n // self.n_folds
            
            self.fold_indices = []
            for i in range(self.n_folds):
                start = i * fold_size
                end = start + fold_size if i < self.n_folds - 1 else self.n
                self.fold_indices.append(indices[start:end].tolist())
    
    def split(self):
        """Generate train/val splits for each fold.
        
        Yields:
            Tuple of (train_dataset, val_dataset) for each fold
        """
        for val_fold_idx in range(self.n_folds):
            # Validation fold
            val_indices = self.fold_indices[val_fold_idx]
            
            # Training folds (all others)
            train_indices = []
            for i, fold in enumerate(self.fold_indices):
                if i != val_fold_idx:
                    train_indices.extend(fold)
            
            train_dataset = Subset(self.dataset, train_indices)
            val_dataset = Subset(self.dataset, val_indices)
            
            yield train_dataset, val_dataset
    
    def get_fold(self, fold_idx):
        """Get a specific fold split.
        
        Args:
            fold_idx: fold index (0 to n_folds-1)
        
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        assert 0 <= fold_idx < self.n_folds, f"fold_idx must be in [0, {self.n_folds})"
        
        val_indices = self.fold_indices[fold_idx]
        train_indices = []
        for i, fold in enumerate(self.fold_indices):
            if i != fold_idx:
                train_indices.extend(fold)
        
        train_dataset = Subset(self.dataset, train_indices)
        val_dataset = Subset(self.dataset, val_indices)
        
        return train_dataset, val_dataset


def create_dataloaders(
    train_dataset,
    val_dataset=None,
    test_dataset=None,
    batch_size=16,
    num_workers=0,
    shuffle_train=True,
    shuffle_val=False,
    shuffle_test=False,
    pin_memory=True
):
    """Create DataLoaders for train/val/test datasets.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset (optional)
        test_dataset: Test dataset (optional)
        batch_size: Batch size for all dataloaders
        num_workers: Number of workers for data loading
        shuffle_train: Shuffle training data (default True)
        shuffle_val: Shuffle validation data (default False)
        shuffle_test: Shuffle test data (default False)
        pin_memory: Pin memory for faster GPU transfer (default True)
    
    Returns:
        Dictionary with keys 'train', 'val', 'test' (val/test only if provided)
    """
    loaders = {}
    
    loaders['train'] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    if val_dataset is not None:
        loaders['val'] = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=shuffle_val,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    
    if test_dataset is not None:
        loaders['test'] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=shuffle_test,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    
    return loaders


# Convenience function for common workflow
def get_train_val_loaders(
    dataset,
    val_ratio=0.2,
    batch_size=16,
    stratify_by="category",
    random_seed=42,
    num_workers=0
):
    """One-line function to get train/val dataloaders with splitting.
    
    Args:
        dataset: PyTorch Dataset instance
        val_ratio: Validation split ratio
        batch_size: Batch size
        stratify_by: Stratification method
        random_seed: Random seed
        num_workers: Number of workers
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_ds, val_ds = train_val_split(
        dataset,
        val_ratio=val_ratio,
        stratify_by=stratify_by,
        random_seed=random_seed
    )
    
    loaders = create_dataloaders(
        train_ds,
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    return loaders['train'], loaders['val']


__all__ = [
    "train_val_test_split",
    "train_val_split",
    "KFoldCV",
    "create_dataloaders",
    "get_train_val_loaders"
]
