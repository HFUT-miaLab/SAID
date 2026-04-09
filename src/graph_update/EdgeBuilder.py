import torch
import torch.nn as nn
import torch.nn.functional as F
import gc  # Garbage collection

from torch.amp import autocast, GradScaler
from typing import List, Tuple, Dict


class EdgeBuilder(nn.Module):
    """Edge builder module that constructs edge features using node features and positional information"""
    
    def __init__(self,
                 hidden_dim: int,
                 meta_paths: List[Tuple[str, str, str]],
                 dtype: torch.dtype = torch.float16
                 ):
        """
        Initialize edge builder
        :param hidden_dim: Hidden dimension for edge embeddings
        :param meta_paths: List of meta-paths defining edge relationships
        :param dtype: Data type for computation (float16 saves memory)
        """
        super().__init__()
        self.connections = [(src, dst) for src, rel, dst in meta_paths]
        self.dtype = dtype  # Computation data type, float16 saves memory

        # Position encoder for relative position encoding
        self.pos_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim // 4),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 4)
        )

        # Edge embedding generator combining node features and position
        self.edge_emb_yielder = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim + hidden_dim // 4),
            nn.Linear(2 * hidden_dim + hidden_dim // 4, 3 * hidden_dim),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU()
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

    def forward(self, data):
        """
        Forward pass to build edge features for all edge types
        :param data: Heterogeneous graph data
        :return: Updated graph with edge features and average edge count
        """
        total_edges = 0
        processed_pairs = 0
        for edge_key in data.edge_types:
            if '_v' not in '__'.join(edge_key):
                continue
            try:
                num_edges = self._assign_values_to_edges(data, edge_key)
                total_edges += num_edges
                processed_pairs += 1
            except Exception as e:
                import traceback
                error_msg = f"Error processing {edge_key}: {str(e)}\n{traceback.format_exc()}"
                print(error_msg)

            # Optimize memory cleanup - clean after processing each node type
            torch.cuda.empty_cache()

        gc.collect()
        avg_edges = total_edges / max(processed_pairs, 1) if processed_pairs > 0 else 0
        return data, avg_edges

    def _assign_values_to_edges(self, data, edge_key):
        """
        Assign feature values to edges using node features and positional differences
        :param data: Heterogeneous graph data
        :param edge_key: Edge type tuple (src_type, relation, dst_type)
        :return: Number of edges processed
        """
        src_type, rel, dst_type = edge_key
        src_idx, dst_idx = data[edge_key].edge_index

        with autocast(device_type='cuda', dtype=self.dtype):
            # Encode relative positions
            src_pos, dst_pos = data[src_type].pos[src_idx], data[dst_type].pos[dst_idx]
            pos_delta_emb = self.pos_encoder(src_pos - dst_pos)
            
            # Get source and destination node features
            src_edge_emb = data[src_type].x[src_idx]
            dst_edge_emb = data[dst_type].x[dst_idx]
            
            # Combine node features and position encoding to create edge embeddings
            edge_embs = self.edge_emb_yielder(torch.cat([src_edge_emb, dst_edge_emb, pos_delta_emb], dim=-1))

        data[edge_key].weight = edge_embs

        return src_idx.size(0)

