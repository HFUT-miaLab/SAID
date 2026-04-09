"""
Training and Validation Utilities for SAID Model

This module provides training and validation functions specifically designed 
for the SAID (Spatial Interaction and Attention Discovery) model.

Main Components:
- train_one_epoch_said(): Train model for one epoch with gradient accumulation
- validate_one_epoch_said(): Validate model and compute metrics (ACC, F1, AUC)

Features:
- Mixed precision training (FP16) using torch.cuda.amp
- Gradient accumulation for effective larger batch sizes
- Gradient clipping for training stability
- Automatic metric computation (accuracy, F1-score, AUC-ROC)
- Progress bar display using tqdm
"""

import random
import sys

import torch
from sklearn.metrics import f1_score, roc_auc_score
from sympy.physics.quantum.density import entropy
from tqdm import tqdm
import torch.nn as nn
from torch.amp import autocast, GradScaler
import torch.nn.functional as F
import numpy as np


def train_one_epoch_said(net, train_loader, optimizer, device, accumulation_steps=5):
    """
    Train SAID model for one epoch with gradient accumulation and mixed precision.
    
    This function implements a complete training loop with:
    - Automatic mixed precision (AMP) for faster training
    - Gradient accumulation to simulate larger batch sizes
    - Gradient clipping to prevent exploding gradients
    - Real-time progress tracking
    
    Args:
        net: SAID model instance (will be set to train mode)
        train_loader: DataLoader providing (graph, slide_id) batches
        optimizer: Optimizer instance (e.g., AdamW)
        device: Device to run training on ('cuda' or 'cpu')
        accumulation_steps: Number of steps to accumulate gradients before update (default: 5)
        
    Returns:
        Tuple containing:
        - avg_train_loss: Average training loss for the epoch
        - avg_train_accuracy: Average training accuracy for the epoch  
        - avg_edge_nums: Average number of edges per sample
        
    Training Process:
        1. Forward pass with FP16 precision
        2. Compute cross-entropy loss
        3. Normalize loss by accumulation_steps
        4. Backward pass (accumulate gradients)
        5. Every accumulation_steps: clip gradients and update parameters
        6. Track metrics and update progress bar
        
    Example:
        >>> train_loss, train_acc, edge_num = train_one_epoch_said(
        ...     model, train_loader, optimizer, device, accumulation_steps=5
        ... )
    """
    # Initialize gradient scaler for mixed precision training
    scaler = GradScaler()
    train_loss = torch.zeros(1).to(device)
    train_accuracy = torch.zeros(1).to(device)
    edge_nums = 0.0
    net.to(device)
    
    # Set model to training mode (enables dropout, batchnorm updates, etc.)
    net.train()
    
    # Wrap loader with tqdm for progress bar
    train_loader = tqdm(train_loader, file=sys.stdout, leave=False)
    
    # Initialize sample counter
    num_sample = 0.0
    # Gradient accumulation counter
    accumulation_counter = 0

    # Define loss function
    criterion = nn.CrossEntropyLoss()
    
    # Iterate through training batches
    for index, (graph, slide_id) in enumerate(train_loader):
        graph.to(device)
        num_sample += 1
        
        # Forward pass with automatic mixed precision
        with autocast(device_type='cuda', dtype=torch.float16):
            label = graph.label[0]
            out, edge_num, attention_weights = net(graph)

            # Compute cross-entropy loss with numerical stability
            loss = criterion(out + 1e-10, torch.tensor([label]).to(device))

            # Normalize loss by accumulation steps (gradients will be averaged later)
            loss = loss / accumulation_steps

            # Accumulate loss and accuracy metrics
            edge_nums += edge_num
            predictions = torch.max(out, 1)[1]
            train_accuracy += torch.eq(predictions, label).sum()

        # Scaled backward pass (preserves gradient precision in FP16)
        scaler.scale(loss).backward()
        train_loss += loss.detach() * accumulation_steps
        accumulation_counter += 1

        # Update parameters after accumulating enough gradients
        if accumulation_counter % accumulation_steps == 0:
            # Unscale gradients for clipping
            scaler.unscale_(optimizer)
            # Clip gradients to prevent exploding gradients (max norm = 5.0)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            # Optimizer step with scaled gradients
            scaler.step(optimizer)
            scaler.update()
            # Clear gradients for next accumulation cycle
            optimizer.zero_grad()

        # Update progress bar with current metrics
        train_loader.desc = (f"train_loss: {train_loss.item() / num_sample:.6f},"
                             f" train_accuracy: {train_accuracy.item() / num_sample:.6f}"
                             f" edge_nums: {edge_nums / num_sample:.6f}")
        
        # Free memory
        del graph, out, loss
        torch.cuda.empty_cache()

    # Handle remaining gradients if not divisible by accumulation_steps
    if accumulation_counter % accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    # Compute average metrics
    train_loss /= num_sample
    train_accuracy /= num_sample
    edge_nums /= num_sample
    
    # Return average training loss, accuracy, and edge count
    return train_loss.item(), train_accuracy.item(), edge_nums


def validate_one_epoch_said(net, val_loader, device):
    """
    Validate SAID model for one epoch and compute evaluation metrics.
    
    This function performs inference on validation data and computes:
    - Validation loss (weighted cross-entropy)
    - Validation accuracy
    - Macro F1-score
    - AUC-ROC (automatically handles binary/multi-class)
    
    Args:
        net: SAID model instance (will be set to eval mode)
        val_loader: DataLoader providing (graph, slide_id) batches
        device: Device to run validation on ('cuda' or 'cpu')
        
    Returns:
        Tuple containing:
        - avg_val_loss: Average validation loss
        - avg_val_accuracy: Average validation accuracy
        - val_f1: Macro F1-score
        - val_auc: AUC-ROC score (binary: positive class prob, multi-class: macro OVR)
        
    Validation Process:
        1. Set model to evaluation mode (disables dropout, uses running stats)
        2. Forward pass with FP16 precision (no gradient computation)
        3. Compute weighted cross-entropy loss
        4. Convert logits to probabilities via softmax
        5. Collect predictions and true labels
        6. Compute F1-score and AUC-ROC
        
    Class Weights:
        Uses weighted cross-entropy with weights [1.18, 6.57] to handle
        class imbalance (adjust based on your dataset distribution).
        
    Example:
        >>> val_loss, val_acc, val_f1, val_auc = validate_one_epoch_said(
        ...     model, val_loader, device
        ... )
        >>> print(f"Val Acc: {val_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
    """
    val_loss = torch.zeros(1).to(device)
    val_accuracy = torch.zeros(1).to(device)
    net.to(device)
    
    # Storage for metric computation
    all_predictions = []
    all_true_labels = []
    all_probabilities = []
    
    # Set model to evaluation mode
    net.eval()
    
    # Wrap loader with tqdm for progress bar
    val_loader = tqdm(val_loader, file=sys.stdout, leave=False)
    
    # Initialize sample counter
    num_sample = 0.0
    
    # Weighted cross-entropy loss (handles class imbalance)
    # Adjust weights based on your dataset's class distribution
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.18, 6.57]).to(device))
    
    # Validation loop (no gradient computation)
    with torch.no_grad(), autocast(device_type='cuda', dtype=torch.float16):
        for index, (graph, slide_id) in enumerate(val_loader):
            graph.to(device)
            num_sample += 1
            label = graph.label[0]
            
            # Forward pass
            out, edge_num, _ = net(graph)

            # Compute weighted loss
            loss = criterion(out + 1e-10, torch.tensor([label]).to(device))

            # Accumulate loss
            val_loss += loss.detach()
            
            # Convert logits to probabilities
            probabilities = F.softmax(out.cpu(), dim=1).numpy()
            # Clip to avoid log(0) in downstream computations
            probabilities = np.clip(probabilities, 1e-10, 1.0)
            # Normalize to ensure valid probability distribution
            probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
            
            # Get predicted class
            predictions = np.argmax(probabilities, axis=1)
            
            # Accumulate accuracy
            val_accuracy += (predictions == label).sum()
            
            # Store for metric computation
            all_predictions.append(predictions)
            all_true_labels.append(label)
            all_probabilities.append(probabilities)
            
            # Update progress bar
            val_loader.desc = (f"val_loss: {val_loss.item() / num_sample:.6f},"
                               f" val_accuracy: {val_accuracy.item() / num_sample:.6f}")
            
            # Free memory
            del graph, out, loss
            torch.cuda.empty_cache()
        
        # Concatenate all predictions and labels
        all_predictions = np.concatenate(all_predictions)
        all_true_labels = np.array(all_true_labels)
        all_probabilities = np.concatenate(all_probabilities)
        
        # Compute macro F1-score
        val_f1 = f1_score(all_true_labels, all_predictions, average='macro')

        # Compute AUC-ROC (automatically handles binary vs multi-class)
        num_classes = len(np.unique(all_true_labels))
        if num_classes == 2:
            # Binary classification: use probability of positive class
            val_auc = roc_auc_score(all_true_labels, all_probabilities[:, 1])
        else:
            # Multi-class classification: macro average, one-vs-rest
            val_auc = roc_auc_score(all_true_labels, all_probabilities,
                                    average='macro', multi_class='ovr')

        # Compute average metrics
        val_loss /= num_sample
        val_accuracy /= num_sample
        
        # Return validation metrics
        return val_loss.item(), val_accuracy.item(), val_f1, val_auc
