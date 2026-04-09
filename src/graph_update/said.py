import math
import random
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast

from src.graph_update.EdgeAssigner import EdgeAssigner
from src.graph_update.HANBlock import HANBlock


class NodeProjectionAndEnhancement(nn.Module):
    """Node feature projection and type-aware enhancement module"""
    
    def __init__(self, in_dim, hidden_dim, node_types_to_idx, dtype=torch.float16):
        """
        Initialize node projection and enhancement
        :param in_dim: Input feature dimension
        :param hidden_dim: Hidden dimension for projected features
        :param node_types_to_idx: Mapping from node type names to indices
        :param dtype: Data type for computation
        """
        super().__init__()
        self.dtype = dtype
        self.node_types_to_idx = node_types_to_idx
        
        # Type-specific adapters for each node type
        self.type_adapters = nn.ModuleDict({
            t: nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.4)
            )
            for t in node_types_to_idx.keys()
        })
        
        # Learnable type embeddings
        self.type_embeddings = nn.Embedding(len(node_types_to_idx.keys()), hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)  # Weight initialization
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.1)  # Bias initialization
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.xavier_uniform_(self.type_embeddings.weight)

    def forward(self, node_features, node_type):
        """
        Forward pass to project and enhance node features with type information
        :param node_features: Input node features
        :param node_type: Node type string
        :return: Enhanced node features with type embedding
        """
        with autocast(device_type='cuda', dtype=self.dtype):
            device = node_features.device
            # Project features through type-specific adapter
            adapted = self.type_adapters[node_type](node_features)
            # Get type embedding
            type_embed = self.type_embeddings(torch.tensor([self.node_types_to_idx[node_type]], device=device))
            # Combine adapted features with type embedding
            feats_enhanced = adapted + type_embed

        return self.layer_norm(feats_enhanced)


class SAID(nn.Module):
    """SAID model integrating heterogeneous graph learning with class-conditional attention"""
    
    def __init__(self, in_dim, hidden_dim, num_classes, metadata, num_heads=4,
                 num_blocks=3, edge_assigner_max_keep=0.4, mask=False):
        """
        Initialize SAID model
        :param in_dim: Input feature dimension
        :param hidden_dim: Hidden dimension for all layers
        :param num_classes: Number of classification classes
        :param metadata: Graph metadata (node_types, edge_types)
        :param num_heads: Number of attention heads in HAN blocks
        :param num_blocks: Number of HAN blocks
        :param edge_assigner_max_keep: Maximum edge keep ratio for edge assigner
        :param mask: Whether to apply masking during training
        """
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.node_type_to_idx = {
            'Tumor': 0, 'Stroma': 1, 'Immune': 2, 'Normal': 3, 'Necrotic': 4,
        }
        self.mask = mask
        
        # Masking ratios for different components
        self.mask_ratio_range = {'node': (0.1, 0.3),
                                 'meta_inter': (0.1, 0.2),
                                 'meta_intra': (0.1, 0.2),
                                 }
        self.temp_mask_ratio = {key: item[1] for key, item in self.mask_ratio_range.items()}

        # HAN blocks for message passing
        self.han_blocks = nn.ModuleList([
            HANBlock(hidden_dim, hidden_dim, metadata, heads=num_heads, dropout=0.1, scale=True)
            for _ in range(num_blocks)
        ])

        # Node projection and enhancement module
        self.node_projection_and_enhancement = NodeProjectionAndEnhancement(
            in_dim=in_dim, hidden_dim=hidden_dim,
            node_types_to_idx=self.node_type_to_idx
        )

        # Edge assigner for dynamic edge pruning
        self.edge_assigner = EdgeAssigner(
            hidden_dim=hidden_dim, meta_paths=metadata[1],
            node_types_to_idx=self.node_type_to_idx,
            max_keep=edge_assigner_max_keep,
            final_max_keep=edge_assigner_max_keep
        )

        # Class-conditional attention components
        self.attention_dim = 256  # Balanced size

        # Unified pathway for meta-path encoding and key projection
        self.meta_path_to_key = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.attention_dim),  # Direct to attention space
            nn.GELU(),
        )

        self.meta_path_to_value = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.attention_dim),  # Direct to attention space
            nn.GELU(),
        )
        k = 1
        # Class-specific query projections
        self.class_mp_queries = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.attention_dim),
                nn.GELU(),
            ) for _ in range(k)
        ])

        self.glob_norm = nn.LayerNorm(hidden_dim)

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + k * self.attention_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.01)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def apply_node_mask(self, data):
        """
        Apply random masking to nodes for regularization during training
        :param data: Heterogeneous graph data
        :return: Graph with masked node features
        """
        node_type_list = [node_type for node_type in data.node_types if node_type != 'Others']
        num_items = random.randint(1, len(node_type_list))
        masked_node_types = random.sample(node_type_list, num_items)

        for node_type in masked_node_types:
            if node_type == 'Others' or node_type not in self.node_type_to_idx:
                continue

            x = data[node_type].x
            num_nodes = x.size(0)
            if num_nodes < 2:
                continue

            with torch.no_grad():
                # Calculate type statistics
                type_mean = x.mean(dim=0, keepdim=True)
                type_std = x.std(dim=0, keepdim=True)

                # Determine number of nodes to mask
                num_mask = max(1, min(num_nodes - 1, int(num_nodes * self.temp_mask_ratio['node'])))

                # Select random nodes to mask
                mask_idx = torch.randint(
                    0, num_nodes, (min(2 * num_mask, num_nodes),),
                    device=x.device
                ).unique()[:num_mask]

                # Generate replacement vectors from same type distribution
                mask_vectors = type_mean + type_std * torch.randn(
                    len(mask_idx), x.size(1), device=x.device)

                # Occasionally replace with vectors from other types (cross-type contamination)
                if random.random() < 0.5:
                    other_type = random.choice([nt for nt in node_type_list if nt != node_type])
                    if other_type in data.node_types and data[other_type].x.size(0) > 1:
                        other_x = data[other_type].x
                        other_mean = other_x.mean(dim=0)
                        other_std = other_x.std(dim=0)

                        num_replace = max(1, int(len(mask_idx) * 0.15))
                        replace_idx = torch.randperm(len(mask_idx))[:num_replace]

                        replace_vectors = other_mean + other_std * torch.randn(
                            num_replace, x.size(1), device=x.device)

                        mask_vectors[replace_idx] = replace_vectors

            # Apply masking
            new_x = torch.empty_like(x)
            new_x[:] = x  # Copy original values
            new_x[mask_idx] = mask_vectors.to(x.dtype)  # Apply mask
            data[node_type].x = new_x

        return data

    @staticmethod
    def select_meta_paths(edge_types_dict):
        """
        Randomly select meta-paths for masking during training
        :param edge_types_dict: Dictionary of edge types
        :return: List of selected meta-paths to mask
        """
        all_meta_paths = list(edge_types_dict)
        inter_paths = [mp for mp in all_meta_paths if "inter" in mp]
        intra_paths = [mp for mp in all_meta_paths if "intra" in mp]

        mask_paths = []

        # Randomly select inter-class paths
        if random.random() < 0.5 and inter_paths:
            num_mask_inter = random.randint(1, int(len(inter_paths) * 0.5))
            mask_paths.extend(random.sample(inter_paths, num_mask_inter))

        # Randomly select intra-class paths
        if random.random() < 0.5 and inter_paths:
            num_mask_intra = random.randint(1, int(len(intra_paths) * 0.5))
            mask_paths.extend(random.sample(intra_paths, num_mask_intra))

        return mask_paths

    def update_mask_ratio(self, epoch, max_epochs=100, warmup_epoch=30):
        """
        Update masking ratios with linear annealing schedule
        :param epoch: Current training epoch
        :param max_epochs: Maximum number of epochs
        :param warmup_epoch: Number of warmup epochs before annealing starts
        """
        if epoch < warmup_epoch:
            # During warmup, use maximum masking ratios
            self.temp_mask_ratio = {key: item[1] for key, item in self.mask_ratio_range.items()}
        else:
            if epoch < max_epochs:
                # Linear annealing from max to min
                self.temp_mask_ratio = {key: item[0] + (item[1] - item[0]) * (1 - (epoch - warmup_epoch) / (max_epochs - warmup_epoch))
                                        for key, item in self.mask_ratio_range.items()}
            else:
                # After max_epochs, use minimum masking ratios
                self.temp_mask_ratio = {key: item[0] for key, item in self.mask_ratio_range.items()}

    def compute_class_conditional_attention(self, meta_dict):
        """
        Compute attention patterns for all classes using meta-path representations
        :param meta_dict: Dictionary mapping meta-path types to their global representations
        :return: Combined representation and attention weights
        """
        if not meta_dict:
            # Return dummy values maintaining shape consistency
            dummy_global = torch.zeros(1, self.hidden_dim, device=self.temperature.device)
            dummy_class = torch.zeros(1, self.num_classes * self.attention_dim,
                                      device=self.temperature.device)
            return torch.cat([dummy_global, dummy_class], dim=1), {}

        mp_types = list(meta_dict.keys())
        mp_reps = torch.stack(list(meta_dict.values()))  # [num_mp, hidden_dim]

        # Project meta-path representations to key and value spaces
        mp_keys = self.meta_path_to_key(mp_reps)  # [num_mp, attention_dim]
        mp_values = self.meta_path_to_value(mp_reps)

        # Compute attention for each class
        scale = math.sqrt(self.attention_dim)

        all_attention_weights = {}
        class_features = []

        for class_idx, query_proj in enumerate(self.class_mp_queries):
            # Generate class-specific query from mean of meta-path reps
            query = query_proj(mp_reps.mean(dim=0, keepdim=True))  # [1, attention_dim]

            # Compute attention scores
            scores = torch.matmul(mp_keys, query.t()).squeeze(-1) / scale  # [num_mp]
            weights = F.softmax(scores, dim=0)  # [num_mp]

            all_attention_weights = [
                (mp_type, weight.item()) for mp_type, weight in zip(mp_types, weights)
            ]

            # Weighted sum of values
            class_feature = torch.matmul(weights.unsqueeze(0), mp_values)  # [1, attention_dim]
            class_features.append(class_feature)

        # Global representation (mean of all meta-paths)
        global_rep = self.glob_norm(mp_reps.mean(dim=0, keepdim=True))  # [1, hidden_dim]

        # Concatenate all class features
        class_features_concat = torch.cat(class_features, dim=1)  # [1, num_classes * attention_dim]

        # Final representation: global + all class features
        combined_rep = torch.cat([global_rep, class_features_concat], dim=1)

        return combined_rep, all_attention_weights


    def forward(self, data, return_visualization_data=False):
        """
        Forward pass with optional visualization data collection

        Args:
            data: HeteroData graph containing node features and edge information
            return_visualization_data: If True, collect edge-level attention for visualization

        Returns:
            If return_visualization_data=False (default):
                logits, edge_num, attention_weights
            If return_visualization_data=True:
                logits, edge_num, attention_weights, visualization_data
        """
        # Apply node masking during training if enabled
        if self.training and self.mask and random.random() < 0.5:
            data = self.apply_node_mask(data)

        # Node projection: enhance features with type embeddings
        for nt in data.node_types:
            data[nt].x = self.node_projection_and_enhancement(data[nt].x, nt)

        # Edge assignment: dynamically prune less important edges
        data, edge_num = self.edge_assigner(data, 0.5)

        # Prepare edge data dictionary for HAN blocks
        edge_data_dict = {}
        for edge_type in data.edge_types:
            edge_store = data[edge_type]
            edge_data_dict[edge_type] = (
                edge_store.edge_index, edge_store.weight
            )

        # HAN blocks for message passing
        x = data.x_dict
        residuals = []
        meta_dict = {}
        edge_attention_dict = {}  # Store edge attention from last block

        for i, block in enumerate(self.han_blocks):
            # Select meta-paths for masking during training
            if self.training and self.mask:
                mask_paths = self.select_meta_paths(edge_data_dict.keys())
            else:
                mask_paths = None

            is_last_block = (i == len(self.han_blocks) - 1)

            # Only collect edge attention from last block when requested
            if is_last_block:
                if return_visualization_data:
                    x_new, meta_dict, edge_attention_dict = block(
                        x, edge_data_dict,
                        return_metapath_global_reps=True,
                        return_edge_attention=True,
                        mask_paths=mask_paths,
                        mask_ratio=self.temp_mask_ratio
                    )
                else:
                    x_new, meta_dict = block(
                        x, edge_data_dict,
                        return_metapath_global_reps=True,
                        return_edge_attention=False,
                        mask_paths=mask_paths,
                        mask_ratio=self.temp_mask_ratio
                    )
            else:
                x_new = block(x, edge_data_dict,
                              mask_paths=mask_paths,
                              mask_ratio=self.temp_mask_ratio)

            # Residual connections for stable training
            if i > 0:
                for nt in x:
                    if nt in residuals[i - 1] and nt in x_new:
                        x_new[nt] = x_new[nt] + residuals[i - 1][nt]

            residuals.append(x_new)
            x = x_new

        # Class-conditional attention aggregation
        combined_rep, attention_weights = self.compute_class_conditional_attention(meta_dict)

        # Final classification
        logits = self.classifier(combined_rep)

        if return_visualization_data:
            # Package all visualization data
            visualization_data = {
                'meta_path_attention': attention_weights,
                'edge_attention': edge_attention_dict,
                'node_positions': {
                    nt: data[nt].pos.cpu() for nt in data.node_types
                    if hasattr(data[nt], 'pos')
                },
                'edge_indices': {
                    et: data[et].edge_index.cpu() for et in data.edge_types
                }
            }
            return logits, edge_num, attention_weights, visualization_data
        else:
            return logits, edge_num, attention_weights
