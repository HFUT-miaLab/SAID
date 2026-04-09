"""
Graph construction module for building heterogeneous graphs.

This module provides utilities for:
- Constructing intra-class edges using KNN algorithm
- Building inter-class edges with GPU-accelerated similarity computation
- Connected component analysis using Union-Find data structure
- Parallel processing with multi-processing and CUDA streams
"""

from .heterogeneous_graph import DisjointSetUnion, GraphBuilder

__all__ = ['DisjointSetUnion', 'GraphBuilder']
