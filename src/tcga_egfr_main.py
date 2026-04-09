"""
TCGA EGFR Mutation Classification Training and Testing Pipeline

This module implements the complete training and evaluation pipeline for 
classifying EGFR mutations in TCGA lung cancer datasets using the SAID model.

Main Components:
- main(): 5-fold cross-validation training with early stopping
- test(): Model evaluation and interpretability analysis

Usage:
    Training: python tcga_egfr_main.py
    Testing:  Call test() function after training
"""

import os
import sys
import time
from itertools import chain
from pathlib import Path
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

from tqdm import tqdm
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR, MultiStepLR

from src.datasets.tcga_dataset import SAIDDataset, IndicesSampler
from src.graph_construction.heterogeneous_graph import GraphBuilder
from src.utils import loggers
from src.utils.train_utils import train_one_epoch_said, validate_one_epoch_said

from src.utils.args_configuration import args_configuration
from src.graph_update.said import SAID
from torch.amp import autocast


def main():
    """
    Main training function with 5-fold cross-validation.
    
    Implements complete training pipeline including:
    - Dataset loading and fold splitting
    - Model initialization with SAID architecture
    - Multi-group optimizer with different learning rates
    - Warmup + cosine annealing learning rate scheduling
    - Early stopping with adaptive patience
    - Model checkpointing for best performances
    - TensorBoard logging for visualization
    """
    # Generate timestamp for logging directory
    time_line = time.strftime('%Y%m%d%H%M', time.localtime(time.time()))
    log_dir = f"../runs/{time_line}"
    tb_writer = SummaryWriter(log_dir=log_dir)
    logger = loggers.__logfun(log_dir, file_name="log.txt")
    
    # Parse command line arguments and load configuration
    parser = argparse.ArgumentParser(description='train_on_tcga_egfr')
    parser.add_argument('--config', type=str, default=r"../config/tcga_egfr_config.yaml",
                        help='Path to YAML configuration file')
    args = args_configuration(parser, os.path.join(log_dir, "log.txt"))
    config = vars(args)
    
    # Set device (GPU or CPU)
    device = torch.device(config['gpu'] if torch.cuda.is_available() else "cpu")
    logger.info(f"devices count:{torch.cuda.device_count()}")
    logger.info(f"device:{device}")
    
    # Initialize graph builder and metadata
    builder = GraphBuilder()
    metadata = (config['node_types'], [tuple(edge) for edge in config['edge_types']])

    # Load training dataset
    train_val_dataset = SAIDDataset(config, builder, metadata, state="train")
    best_info = {}
    
    # 5-fold cross-validation
    for fold in range(5):
        logger.info(f"fold {fold + 1} as eval data,time:{time.strftime('%Y%m%d%H%M', time.localtime(time.time()))}")
        
        # Split indices: current fold for validation, others for training
        train_indices = [idx for f, indices in train_val_dataset.groups.items() if f != fold for idx in indices]
        random.seed(42)
        random.shuffle(train_indices)
        val_indices = list(train_val_dataset.groups[fold])
        
        # Create samplers for training and validation
        train_indices_sampler = IndicesSampler(train_indices)
        val_indices_sampler = IndicesSampler(val_indices)

        # Initialize SAID model
        model = SAID(
            in_dim=config['in_dim'],
            hidden_dim=config['hidden_dim'],
            num_classes=config['num_classes'],
            metadata=metadata,
            edge_assigner_max_keep=config['edge_assigner_max_keep'],
            mask=config['mask'],
        )

        model.to(device)

        # Define optimizer with multiple parameter groups and different learning rates
        optimizer_groups = [
            # HAN blocks and node projection: base learning rate
            {'params': chain(model.han_blocks.parameters(), model.node_projection_and_enhancement.parameters()),
             'lr': config['lr']},
            # Edge assigner: lower learning rate with weight decay
            {'params': model.edge_assigner.parameters(), 'lr': config['lr'] * 0.5, 'weight_decay': config['wd']},
            # Meta-path attention components: higher learning rate
            {'params': chain(model.meta_path_to_key.parameters(), model.meta_path_to_value.parameters(),
                             model.glob_norm.parameters()), 'lr': 3 * config['lr'], 'weight_decay': config['wd'] * 0.5},
            # Class-specific queries: highest learning rate, no weight decay
            {'params': model.class_mp_queries.parameters(), 'lr': 5 * config['lr'], 'weight_decay': 0},
            # Classifier: moderate learning rate
            {'params': model.classifier.parameters(), 'lr': 2 * config['lr'], 'weight_decay': config['wd']}
        ]

        optimizer = optim.AdamW(optimizer_groups)

        # Learning rate schedulers: warmup + cosine annealing
        cos_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['epochs'] - config['warmup_epochs'],  # Cosine annealing period
            eta_min=config['eta_min']  # Minimum learning rate
        )

        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=config['warmup_epochs']
        )
        
        model.train()
        best_acc = 0.0
        best_auc = 0.0
        best_f1 = 0.0
        best_epoch = {}
        patience = 0
        
        # Training loop
        for epoch in range(config['epochs']):
            # Select scheduler based on epoch
            if epoch >= config['warmup_epochs']:
                scheduler = cos_scheduler
            else:
                scheduler = warmup_scheduler
            
            # Create data loader for training
            train_loader = DataLoader(train_val_dataset, batch_size=1, sampler=train_indices_sampler)

            # Train one epoch
            train_loss, train_acc, edge_num = train_one_epoch_said(model, train_loader, optimizer, device)
            if scheduler is not None:
                scheduler.step()

            # Update masking ratio for regularization
            model.update_mask_ratio(epoch + 1, max_epochs=config['epochs'], warmup_epoch=config['warmup_epochs'])
            
            # Validate
            val_loader = DataLoader(train_val_dataset, batch_size=1, sampler=val_indices_sampler)
            val_loss, val_acc, val_f1, val_auc = validate_one_epoch_said(model, val_loader, device)

            # Log metrics
            logger.info(
                f"Epoch:{epoch + 1:d} train->acc:{train_acc:.6f} loss:{train_loss:.6f} edge_num:{edge_num:.4f} val->acc:{val_acc:.6f} loss:{val_loss:.6f} f1:{val_f1:.6f} auc:{val_auc:.6f}")
            tag_t_v = {'train_loss': train_loss, 'train_acc': train_acc, 'val_loss': val_loss, 'val_acc': val_acc}
            tag_v = {'val_acc': val_acc, 'val_f1': val_f1, 'val_auc': val_auc}
            tb_writer.add_scalars(f'Fold{fold + 1}/all', tag_t_v, epoch + 1)
            tb_writer.add_scalars(f'Fold{fold + 1}/val', tag_v, epoch + 1)
            current_lr = optimizer.param_groups[0]['lr']
            tb_writer.add_scalars(f'Fold{fold + 1}/', {'lr': current_lr}, epoch + 1)
            
            # Create checkpoint directory if not exists
            if not os.path.exists(os.path.join(config['model_save_dir'], f"fold{fold + 1}")):
                os.makedirs(os.path.join(config['model_save_dir'], f"fold{fold + 1}"))

            # Save checkpoint if performance improves
            if val_acc >= best_acc or val_auc >= best_auc or val_f1 >= best_f1:
                torch.save(
                    {'epoch': epoch + 1, 'state_dict': model.state_dict()},
                    os.path.join(config['model_save_dir'], f"fold{fold + 1}", f"{epoch + 1}.pth"))

            # Track best performances
            if val_acc > best_acc + 0.0001 or val_auc > best_auc + 0.0001 or val_f1 > best_f1 + 0.0001:
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_epoch[
                        'best_acc'] = (f"best_ACC epoch {epoch + 1} ACC: {val_acc:.4f}, AUC: {val_auc:.4f}, F1: {val_f1:.4f}",
                                       os.path.join(config['model_save_dir'], f"fold{fold + 1}", f"{epoch + 1}.pth"))
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_epoch[
                        'best_auc'] = (f"best_AUC epoch {epoch + 1} ACC: {val_acc:.4f}, AUC: {val_auc:.4f}, F1: {val_f1:.4f}",
                                       os.path.join(config['model_save_dir'], f"fold{fold + 1}", f"{epoch + 1}.pth"))
                if val_f1 > best_f1:
                    best_f1 = val_f1
                    best_epoch[
                        'best_f1'] = (f"best_F1 epoch {epoch + 1} ACC: {val_acc:.4f}, AUC: {val_auc:.4f}, F1: {val_f1:.4f}",
                                      os.path.join(config['model_save_dir'], f"fold{fold + 1}", f"{epoch + 1}.pth")
                                      )
                patience = 0
            else:
                patience += 1

                # Adaptive patience: longer patience for low accuracy
                effective_patience = config['patience'] * (
                    1.5 if val_acc < 0.5 else
                    1.0
                )

                # Early stopping check
                if patience > effective_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
        
        logger.info(f"{best_epoch['best_acc'][0]}\n{best_epoch['best_auc'][0]}\n{best_epoch['best_f1'][0]}")
        best_info[fold] = best_epoch
    
    tb_writer.close()
    logger.info(f"done!{time.strftime('%Y%m%d%H%M', time.localtime(time.time()))}")



def test():
    """
    Test function for model evaluation and interpretability analysis.
    
    Loads trained models from all 5 folds and evaluates on test set.
    Generates interpretability visualizations using SIADVisualizer.
    
    Returns:
        Prints mean and std of ACC, F1, AUC across all folds
    """
    # Parse arguments and load configuration
    parser = argparse.ArgumentParser(description='test_on_tcga_egfr')
    parser.add_argument('--config', type=str, default=r"../config/tcga_egfr_config.yaml",
                        help='Path to YAML configuration file')
    args = args_configuration(parser)
    config = vars(args)
    device = torch.device(config['gpu'] if torch.cuda.is_available() else "cpu")
    
    # Initialize graph builder and metadata
    builder = GraphBuilder()
    metadata = (config['node_types'], [tuple(edge) for edge in config['edge_types']])
    
    # Initialize SAID model
    net = SAID(
        in_dim=config['in_dim'],
        hidden_dim=config['hidden_dim'],
        num_classes=config['num_classes'],
        metadata=metadata,
        edge_assigner_max_keep=config['edge_assigner_max_keep']
    )
    
    # Storage for results across folds
    nets = []
    loaders = []
    acc_results = []
    f1_results = []
    auc_results = []
    all_meta_path_attn_scores = []
    test_dataset = SAIDDataset(config, builder, state='test', metadata=metadata)
    
    # Data for visualization
    meta_data_list_for_visualization = []
    true_labels_for_visualization = []
    pred_labels_for_visualization = []
    
    # Evaluate each fold
    for i in range(5):
        # Load checkpoint from fold directory
        dir_path = os.path.join(config['best_model_save_dir'], f"fold{i + 1}")
        directory_path = Path(dir_path)
        files = [entry.name for entry in directory_path.iterdir() if entry.is_file()]
        assert len(files) == 1, f"Expected 1 checkpoint file in {dir_path}, found {len(files)}"
        checkpoint_file_path = os.path.join(dir_path, files[0])
        checkpoint = torch.load(checkpoint_file_path)
        net.load_state_dict(checkpoint['state_dict'])
        net.to(device)

        net.eval()
        test_loader = DataLoader(test_dataset, batch_size=1, num_workers=0, pin_memory=True)
        # Wrap with tqdm for progress bar
        test_loader = tqdm(test_loader, file=sys.stdout, leave=False)
        
        # Initialize counters
        num_sample = 0.0
        test_accuracy = 0.0
        all_predictions = []
        all_true_labels = []
        all_probabilities = []
        
        # Evaluation loop with mixed precision
        with torch.no_grad(), autocast(device_type='cuda', dtype=torch.float16):
            for index, (graph, slide_id) in enumerate(test_loader):
                graph.to(device)
                num_sample += 1
                label = graph.label[0]
                
                # Forward pass
                out, edge_nums, meta_path_attn_scores = net(graph)
                all_meta_path_attn_scores.append((slide_id, meta_path_attn_scores, label))
                
                # Convert to probabilities and predictions
                probabilities = F.softmax(out.cpu(), dim=1).numpy()
                probabilities = np.clip(probabilities, 1e-10, 1.0)
                probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
                predictions = np.argmax(probabilities, axis=1)
                
                test_accuracy += (predictions == label).sum()
                
                # Store results
                all_predictions.append(predictions)
                all_true_labels.append(label)
                all_probabilities.append(probabilities)
                
                # Store data for visualization
                meta_data_list_for_visualization.append((
                    f"{slide_id[0]}_fold{i}",
                    meta_path_attn_scores,
                    label,
                    predictions[0]
                ))
                true_labels_for_visualization.append(label)
                pred_labels_for_visualization.append(predictions[0])
                
                # Update progress bar
                test_loader.desc = f" test_accuracy: {test_accuracy.item() / num_sample:.6f}"
            
            # Calculate metrics
            test_accuracy /= num_sample
            all_predictions = np.concatenate(all_predictions)
            all_true_labels = np.array(all_true_labels)
            all_probabilities = np.concatenate(all_probabilities)
            test_f1 = f1_score(all_true_labels, all_predictions, average='macro')

            # Calculate AUC based on number of classes
            num_classes = len(np.unique(all_true_labels))
            if num_classes == 2:
                # Binary classification: use probability of positive class
                test_auc = roc_auc_score(all_true_labels, all_probabilities[:, 1])
            else:
                # Multi-class classification: use one-vs-rest
                test_auc = roc_auc_score(all_true_labels, all_probabilities,
                                         average='macro', multi_class='ovr')

            print(f"Fold{i + 1} acc:{test_accuracy}, F1:{test_f1:.6f}, AUC:{test_auc:.6f}")
            acc_results.append(test_accuracy)
            f1_results.append(test_f1)
            auc_results.append(test_auc)
            del graph, out
            nets.append(net)
            loaders.append(test_loader)

    # Aggregate results across folds
    results_df = pd.DataFrame({'ACC': acc_results, 'F1': f1_results, 'AUC': auc_results})
    mean_results = results_df.mean()
    std_results = results_df.std()
    print(results_df)
    print(f"mean:\n{mean_results}")
    print(f"std:\n{std_results}")

    # Generate interpretability visualizations
    from utils.SIADVisualization import SIADVisualizer
    visualizer = SIADVisualizer(metadata)
    visualizer.process_batch(
        meta_data_list_for_visualization,
        output_dir=f"results/analysis",
        true_labels=true_labels_for_visualization,
        pred_labels=pred_labels_for_visualization
    )


if __name__ == "__main__":
    # Entry point: run training pipeline
    main()
