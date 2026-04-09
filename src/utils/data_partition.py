"""
Data Partitioning Utilities

This module provides functions for splitting datasets into training and validation sets
using k-fold cross-validation strategies.

Main Components:
- get_k_fold(): Standard k-fold split for data/labels lists
- get_k_fold_by_fold_num(): K-fold split using pre-assigned fold numbers in dataset
"""

import random

from torch.utils.data import Sampler


def get_k_fold(data, labels, k_fold, random_state=42, shuffle=True):
    """
    Generator function for k-fold cross-validation splits.
    
    This function shuffles the data (if requested) and divides it into k_fold 
    mutually exclusive subsets. Each iteration yields one subset as validation 
    set and the remaining k-1 subsets as training set.
    
    Args:
        data: List of feature data samples
        labels: List of corresponding labels
        k_fold: Number of folds for cross-validation (e.g., 5 for 5-fold CV)
        random_state: Random seed for reproducibility (default: 42)
        shuffle: Whether to shuffle data before splitting (default: True)
        
    Yields:
        Tuple containing:
        - fold_number: Current fold number (1-indexed)
        - train_data: Training data for current fold
        - train_labels: Training labels for current fold
        - valid_data: Validation data for current fold
        - valid_labels: Validation labels for current fold
        
    Raises:
        AssertionError: If number of samples is less than k_fold
        
    Example:
        >>> data = [sample1, sample2, ..., sample100]
        >>> labels = [0, 1, 0, 1, ...]
        >>> for fold, train_d, train_l, val_d, val_l in get_k_fold(data, labels, 5):
        >>>     print(f"Fold {fold}: {len(train_d)} train, {len(val_d)} val")
    """
    # Calculate dataset size
    num = len(data)
    # Create index list
    indices = list(range(num))
    # Initialize random object with seed
    random.seed(random_state)
    # Shuffle indices if requested
    if shuffle:
        random.shuffle(indices)
    # Ensure dataset size is at least k_fold
    assert int(num / k_fold) >= 1, "Number of samples must >= k_fold"
    # Calculate fold size
    fold_size = num // k_fold
    
    # Generate train/validation splits for each fold
    for i in range(k_fold):
        if i == k_fold - 1:
            # Last fold takes remaining samples
            val_indices = indices[i * fold_size:]
            train_indices = indices[:i * fold_size]
        else:
            val_indices = indices[i * fold_size:(i + 1) * fold_size]
            train_indices = indices[:i * fold_size] + indices[(i + 1) * fold_size:]

        # Get training data and labels by indices
        train_data = [data[i] for i in train_indices]
        train_labels = [labels[i] for i in train_indices]
        # Get validation data and labels by indices
        valid_data = [data[i] for i in val_indices]
        valid_labels = [labels[i] for i in val_indices]

        # Yield fold number (1-indexed), training data/labels, validation data/labels
        yield i+1, train_data, train_labels, valid_data, valid_labels


def get_k_fold_by_fold_num(dataset):
    """
    Generate train/validation splits using pre-assigned fold numbers in dataset.
    
    This function is designed for datasets where each sample already has an 
    assigned fold number (stored in a 'fold' column). It iterates through each 
    fold, using that fold's samples as validation and all others as training.
    
    Args:
        dataset: Dataset object with attributes:
            - fold_num: Total number of folds (int)
            - slide_data: DataFrame with 'fold' column indicating fold assignment
            
    Yields:
        Tuple containing:
        - fold_number: Current fold number (1-indexed)
        - train_data: DataFrame of training samples (all samples not in current fold)
        - validate_data: DataFrame of validation samples (samples in current fold)
        
    Example:
        >>> for fold, train_df, val_df in get_k_fold_by_fold_num(dataset):
        >>>     print(f"Fold {fold}: {len(train_df)} train, {len(val_df)} val")
    """
    # Get number of folds from dataset
    fold_num = dataset.fold_num
    # Get slide data DataFrame
    df = dataset.slide_data
    
    # Iterate through each fold
    for i in range(fold_num):
        # Use fold i as validation set
        validate_data = df[df['fold'] == i]
        # Use all other folds as training set
        train_data = df[df['fold'] != i]
        # Yield fold number (1-indexed), training data, validation data
        yield i+1, train_data, validate_data
