from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense import Linear
from torch_geometric.nn.inits import glorot, reset
from torch_geometric.typing import PairTensor
from torch_geometric.typing import Adj, EdgeType, Metadata, NodeType, OptTensor
from torch_geometric.utils import softmax
from torch_geometric.nn import DeepGCNLayer, GENConv


def group(
        xs: List[Dict[str, Tensor]],
        q: Tensor,
        k_lin: nn.Module,
) -> Tuple[OptTensor, OptTensor, Dict[str, Tensor]]:
    """
    Aggregate outputs from multiple meta-paths using attention mechanism
    :param xs: List of outputs from different edge types, each containing 'out' and 'edge_type'
    :param q: Query vector for attention computation
    :param k_lin: Linear layer to transform outputs for key computation
    :return: Aggregated output, attention weights, and meta-path global representations
    """
    if len(xs) == 0:
        return None, None, {}

    num_metapaths = len(xs)
    tensor_list = [x['out'] for x in xs]
    out_stack = torch.stack(tensor_list, dim=0)  # [num_meta_paths, num_nodes, out_channels]
    if out_stack.numel() == 0:
        return out_stack.view(0, out_stack.size(-1)), None, {}

    num_nodes = out_stack.size(1)
    out_channels = out_stack.size(-1)

    # Transform outputs for attention computation
    transformed_out = k_lin(out_stack)  # [num_meta_paths, num_nodes, out_channels]
    q_broadcast = q.view(1, 1, out_channels).expand(num_metapaths, num_nodes, out_channels)

    # Compute attention scores
    attn_score = torch.sum(transformed_out * q_broadcast, dim=-1)

    # Meta-path level attention (across different edge types)
    attn_metapath = F.softmax(attn_score, dim=0)  # [num_metapaths, num_nodes]
    out_aggregated = torch.sum(attn_metapath.unsqueeze(-1) * out_stack, dim=0)  # [num_nodes, out_channels]

    # Node-level attention for global representation
    attn_nodes = F.softmax(attn_score, dim=1)
    metapath_global_reps = torch.sum(attn_nodes.unsqueeze(-1) * out_stack, dim=1)  # [num_metapaths, out_channels]

    # Build dictionary mapping edge types to their global representations
    mp_glob_reps_dict = {}
    for i, x in enumerate(xs):
        mp_glob_reps_dict[x['edge_type']] = metapath_global_reps[i]

    return out_aggregated, attn_metapath, mp_glob_reps_dict


class HANBlock(MessagePassing):
    """Heterogeneous Attention Network Block for message passing in heterogeneous graphs"""
    
    def __init__(
            self,
            in_channels: Union[int, Dict[str, int]],
            out_channels: int,
            metadata: Metadata,
            heads: int = 1,
            negative_slope=0.2,
            dropout: float = 0.0,
            scale: bool = True,
            **kwargs,
    ):
        """
        Initialize HAN block
        :param in_channels: Input channels, can be int or dict mapping node types to channels
        :param out_channels: Output channels
        :param metadata: Graph metadata containing node types and edge types
        :param heads: Number of attention heads
        :param negative_slope: Negative slope for LeakyReLU
        :param dropout: Dropout probability
        :param scale: Whether to scale attention scores by sqrt(dim)
        """
        super().__init__(aggr='add', node_dim=0, **kwargs)
        if not isinstance(in_channels, dict):
            in_channels = {node_type: in_channels for node_type in metadata[0]}

        self.heads = heads
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.negative_slope = negative_slope
        self.metadata = metadata
        self.dropout = dropout

        # Query parameters for each node type
        self.q_dict = nn.ParameterDict()
        self.q_proj = nn.ModuleDict()
        self.k_lin_dict = nn.ModuleDict()
        for node_type in metadata[0]:
            self.q_dict[node_type] = nn.Parameter(torch.empty(1, out_channels))
            self.q_proj[node_type] = Linear(out_channels, out_channels)
            self.k_lin_dict[node_type] = Linear(out_channels, out_channels)

        # Edge type embeddings and query projection
        self.edge_type_Q = nn.Embedding(len(metadata[1]), out_channels)
        self.edge_query = nn.Linear(out_channels, out_channels)

        # Node feature projection layers
        self.proj = nn.ModuleDict()
        for node_type, in_channels in self.in_channels.items():
            self.proj[node_type] = Linear(in_channels, out_channels)

        # Edge feature key projection layers
        self.edge_k_linears = nn.ModuleDict()
        for edge_type in metadata[1]:
            edge_type_str = '__'.join(edge_type)
            self.edge_k_linears[edge_type_str] = Linear(out_channels, out_channels)

        self.reset_parameters()
        self.scale = scale

    def reset_parameters(self):
        """Reset all learnable parameters"""
        super().reset_parameters()
        reset(self.proj)
        reset(self.edge_k_linears)
        reset(self.q_proj)
        reset(self.k_lin_dict)
        glorot(self.edge_type_Q.weight)
        for node_type in self.q_dict:
            glorot(self.q_dict[node_type])
        self.edge_query.reset_parameters()

    def forward(
            self,
            x_dict: Dict[NodeType, Tensor],
            edge_index_dict: Dict[EdgeType, Tuple[Adj, OptTensor]],
            return_metapath_global_reps: bool = False,
            return_edge_attention: bool = False,
            mask_paths: Optional[List[EdgeType]] = None,
            mask_ratio: Optional[Dict[str, float]] = None
    ) -> Union[Dict[NodeType, OptTensor],
    Tuple[Dict[NodeType, OptTensor], Dict[NodeType, OptTensor]],
    Tuple[Dict[NodeType, OptTensor], Dict[NodeType, OptTensor], Dict]]:
        """
        Forward pass for heterogeneous graph message passing
        :param x_dict: Dictionary mapping node types to features
        :param edge_index_dict: Dictionary mapping edge types to (edge_index, edge_emb) tuples
        :param return_metapath_global_reps: Whether to return meta-path global representations
        :param return_edge_attention: Whether to return edge-level attention weights
        :param mask_paths: List of edge types to apply masking during training
        :param mask_ratio: Masking ratios for different edge types
        :return: Node outputs and optionally meta-path/edge attention information
        """
        H, D = self.heads, self.out_channels // self.heads
        x_node_dict, out_dict = {}, {}

        # Store edge attention if requested
        edge_attention_dict = {}

        # Project node features to hidden space
        for node_type, x in x_dict.items():
            x_node_dict[node_type] = self.proj[node_type](x).view(-1, H, D)
            out_dict[node_type] = []

        # Process each edge type
        for edge_type, (edge_index, edge_emb) in edge_index_dict.items():
            # Apply random masking during training for regularization
            if mask_paths and edge_type in mask_paths and self.training:
                if 'inter' in edge_type:
                    decay_factor, ratio = 0.1, mask_ratio['meta_inter']
                else:
                    decay_factor, ratio = 0.1, mask_ratio['meta_intra']
                mask = torch.rand(edge_emb.size(), device=edge_emb.device) < ratio
                edge_emb = edge_emb * torch.where(
                    mask, decay_factor, torch.tensor(1.0, device=edge_emb.device)
                )

            src_type, _, dst_type = edge_type
            edge_type_str = '__'.join(edge_type)
            edge_type_id = torch.tensor([self.metadata[1].index(edge_type)], device=edge_emb.device)

            # Generate edge type embedding and query vector
            edge_type_emb = self.edge_type_Q(edge_type_id)
            q_vec = self.edge_query(edge_type_emb).view(-1, H, D)

            # Project edge features to key space
            edge_k_linear = self.edge_k_linears[edge_type_str]
            k_vec = edge_k_linear(edge_emb).view(-1, H, D)

            x_src = x_node_dict[src_type]
            x_dst = x_node_dict[dst_type]

            # Message passing with attention
            out = self.propagate(edge_index,
                                 x=(x_src, x_dst),
                                 q_vec=q_vec,
                                 k_vec=k_vec,
                                 size=(x_src.size(0), x_dst.size(0)))

            # Collect edge attention for visualization if requested
            if return_edge_attention:
                with torch.no_grad():
                    # Recompute attention scores (lightweight, just for visualization)
                    scale_val = torch.sqrt(torch.tensor(k_vec.size(-1), device=k_vec.device))
                    if self.scale:
                        attn_score = (k_vec * q_vec).sum(-1) / scale_val
                    else:
                        attn_score = (k_vec * q_vec).sum(-1)

                    # Apply softmax normalization
                    attn_weight = softmax(attn_score, edge_index[1])  # [num_edges, heads]

                    # Store attention weights and edge indices
                    edge_attention_dict[edge_type_str] = {
                        'attention': attn_weight.detach(),
                        'edge_index': edge_index.detach()
                    }

            out = F.leaky_relu(out, self.negative_slope)
            out_dict[dst_type].append({'edge_type': edge_type_str, 'out': out})

        # Aggregate outputs from different meta-paths using attention
        meta_path_global_reps_dicts = {}
        for node_type, edge_type_out in out_dict.items():
            q = self.q_dict[node_type]
            q_projected = self.q_proj[node_type](q)
            k_lin = self.k_lin_dict[node_type]
            out, attn, metapath_global_reps_dict = group(
                edge_type_out, q_projected, k_lin
            )
            out_dict[node_type] = out
            meta_path_global_reps_dicts.update(metapath_global_reps_dict)

        # Return based on requested outputs
        if return_metapath_global_reps and return_edge_attention:
            return out_dict, meta_path_global_reps_dicts, edge_attention_dict
        elif return_metapath_global_reps:
            return out_dict, meta_path_global_reps_dicts
        elif return_edge_attention:
            return out_dict, edge_attention_dict
        else:
            return out_dict

    def message(self,
                x_j: Tensor,
                q_vec: Tensor,
                k_vec: Tensor,
                index: Tensor) -> Tensor:
        """
        Message function for attention-based message passing
        :param x_j: Source node features [num_edges, heads, dim]
        :param q_vec: Query vector from edge type embedding [1, heads, dim]
        :param k_vec: Key vector from edge features [num_edges, heads, dim]
        :param index: Target node indices for softmax aggregation
        :return: Modulated messages [num_edges, out_channels]
        """
        # Compute attention scores using query-key dot product
        scale = torch.sqrt(torch.tensor(k_vec.size(-1), device=x_j.device))
        if self.scale:
            attn_score = (k_vec * q_vec).sum(-1) / scale  # Scaled dot-product attention
        else:
            attn_score = (k_vec * q_vec).sum(-1)

        # Normalize attention weights using softmax over target nodes
        attn_weight = softmax(attn_score, index)  # [E, heads]

        # Apply dropout for regularization
        attn_weight = F.dropout(attn_weight, p=self.dropout, training=self.training)

        # Modulate source node features with attention weights
        modulated_x = x_j * attn_weight.unsqueeze(-1)  # [E, heads, dim]

        # Reshape to expected output format
        return modulated_x.view(-1, self.out_channels)  # [E, out_channels]

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.out_channels}, '
                f'heads={self.heads})')
