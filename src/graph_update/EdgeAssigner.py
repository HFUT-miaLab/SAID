import torch
import torch.nn as nn
import torch.nn.functional as F
import gc

from torch.amp import autocast, GradScaler
from typing import List, Tuple, Dict


class EdgeAssigner(nn.Module):
    """Dynamic edge assignment module that learns edge importance and prunes less important edges"""
    
    def __init__(self,
                 hidden_dim: int,
                 node_types_to_idx: Dict[str, int],
                 meta_paths: List[Tuple[str, str, str]],
                 dtype: torch.dtype = torch.float16,
                 min_keep: float = 0.001,
                 max_keep: float = 0.400,
                 final_max_keep: float = 0.400,
                 pre_keep_num: int = 10000,
                 ):
        """
        Initialize edge assigner
        :param hidden_dim: Hidden dimension for edge embeddings
        :param node_types_to_idx: Mapping from node type names to indices
        :param meta_paths: List of meta-paths defining edge relationships
        :param dtype: Data type for computation (float16 saves memory)
        :param min_keep: Minimum edge keep ratio
        :param max_keep: Initial maximum edge keep ratio
        :param final_max_keep: Final maximum edge keep ratio after annealing
        :param pre_keep_num: Number of edges to keep in preliminary screening
        """
        super().__init__()
        self.connections = [(src, dst) for src, rel, dst in meta_paths]
        self.dtype = dtype
        self.grad_clip_value = 2.0
        self.edge_smoothing = nn.Parameter(torch.tensor(0.1))
        self.min_keep = min_keep
        self.max_keep = self.initial_max_keep = max_keep
        self.final_max_keep = final_max_keep
        self.pre_keep_num = pre_keep_num
        
        # Edge importance predictor
        self.imp_predictor = nn.Linear(hidden_dim, 1)
        
        # Edge embedding generator
        self.edge_emb_yielder = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, 3 * hidden_dim),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU()
        )
        
        # Lightweight scorer for preliminary edge filtering
        self.light_scorer = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim // 8),
            nn.ReLU(),
            nn.Linear(hidden_dim // 8, 1)
        )
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.01)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def update_keep_ratio(self, epoch, max_epochs=100):
        """
        Update edge keep ratio with linear annealing
        :param epoch: Current training epoch
        :param max_epochs: Maximum number of epochs
        """
        self.max_keep = self.final_max_keep + (1 - epoch / max_epochs) * (
                self.initial_max_keep - self.final_max_keep
        )

    def forward(self, data, current_temp):
        """
        Forward pass to assign importance scores to edges
        :param data: Heterogeneous graph data
        :param current_temp: Current temperature for Gumbel-Softmax
        :return: Updated graph data and average number of edges
        """
        total_edges = 0
        processed_pairs = 0
        for src_type, rel, dst_type in data.edge_types:
            try:
                if rel == 'intra':
                    num_edges = self._assign_values_to_intra_edges(data, src_type)
                else:
                    num_edges = self._process_component_pair(data, src_type, dst_type, current_temp)
                total_edges += num_edges
                processed_pairs += 1
            except Exception as e:
                import traceback
                error_msg = f"Error processing {src_type}-{dst_type}: {str(e)}\n{traceback.format_exc()}"
                print(error_msg)

            torch.cuda.empty_cache()

        gc.collect()
        avg_edges = total_edges / max(processed_pairs, 1) if processed_pairs > 0 else 0
        return data, avg_edges

    def clip_gradients(self):
        """Gradient clipping with exception handling"""
        if self.training:
            try:
                params = [p for p in self.parameters() if p.requires_grad]
                if params:
                    torch.nn.utils.clip_grad_norm_(params, self.grad_clip_value)
            except Exception as e:
                print(f"Gradient clipping failed: {e}")

    def _process_component_pair(self, data, src_type, dst_type, current_temp):
        """
        Process inter-class edge pairs with importance scoring and pruning
        :param data: Heterogeneous graph data
        :param src_type: Source node type
        :param dst_type: Destination node type
        :param current_temp: Temperature for Gumbel-Softmax
        :return: Number of valid edges after pruning
        """
        edge_key = src_type, "inter", dst_type
        edge_index = data[edge_key].edge_index
        data[edge_key].edge_index = None
        src_nodes = data[src_type].x
        dst_nodes = data[dst_type].x

        with autocast(device_type='cuda', dtype=self.dtype):
            src_idx, dst_idx = edge_index[0], edge_index[1]
            src_edge_emb = src_nodes[src_idx]
            dst_edge_emb = dst_nodes[dst_idx]
            
            # Preliminary screening to reduce computation for large edge sets
            if src_idx.shape[0] > self.pre_keep_num:
                pair_features = torch.cat([src_edge_emb, dst_edge_emb], dim=-1)
                light_scores = self.light_scorer(pair_features).squeeze()
                _, pre_indices = torch.topk(light_scores, self.pre_keep_num)
                edge_index = edge_index[:, pre_indices]
                src_edge_emb = src_edge_emb[pre_indices]
                dst_edge_emb = dst_edge_emb[pre_indices]

            # Generate edge embeddings
            edge_embs = self.edge_emb_yielder(torch.cat([src_edge_emb, dst_edge_emb], dim=-1))
            combined_scores = self.imp_predictor(edge_embs)
            imp_ratio = torch.sigmoid(combined_scores).mean().item()

            # Calculate keep ratio based on training mode
            if self.training:
                keep_ratio = self.min_keep + (self.max_keep - self.min_keep) * imp_ratio
            else:
                keep_ratio = self.final_max_keep

            num_keep = max(int(combined_scores.numel() * keep_ratio), 1)

            if self.training:
                # Gumbel-Softmax for differentiable sampling
                uniform = torch.rand_like(combined_scores)
                gumbel_noise = -torch.log(-torch.log(uniform + 1e-10) + 1e-10)
                noisy_scores = (combined_scores + gumbel_noise) / current_temp
                edge_probs = torch.sigmoid(noisy_scores)
            else:
                edge_probs = torch.sigmoid(combined_scores / current_temp)

            # Determine threshold for edge selection
            if edge_probs.numel() - num_keep <= 0:
                threshold = edge_probs.min()
            else:
                threshold = torch.kthvalue(edge_probs.flatten(), edge_probs.numel() - num_keep).values

            if self.training:
                # Straight-through estimator
                hard_mask = (edge_probs >= threshold).float()
                soft_mask = torch.sigmoid((edge_probs - threshold) / self.edge_smoothing)
                edge_mask = hard_mask - soft_mask.detach() + soft_mask
            else:
                edge_mask = (edge_probs >= threshold).float()

        valid_edge_index = edge_index[:, edge_mask.bool().flatten()]
        valid_embs = edge_embs[edge_mask.bool().flatten()]

        data[src_type, "inter", dst_type].edge_index = valid_edge_index
        data[src_type, "inter", dst_type].weight = valid_embs

        return valid_edge_index.size(1)

    def _assign_values_to_intra_edges(self, data, node_type):
        """
        Assign embeddings to intra-class edges without pruning
        :param data: Heterogeneous graph data
        :param node_type: Node type for intra-class edges
        :return: Number of intra-class edges
        """
        edge_key = node_type, "intra", node_type
        src_idx, dst_idx = data[edge_key].edge_index
        node_features = data[node_type].x

        with autocast(device_type='cuda', dtype=self.dtype):
            src_edge_emb = node_features[src_idx]
            dst_edge_emb = node_features[dst_idx]
            edge_embs = self.edge_emb_yielder(torch.cat([src_edge_emb, dst_edge_emb], dim=-1))

        data[node_type, "intra", node_type].weight = edge_embs

        return src_idx.size(0)

