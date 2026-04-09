import concurrent
import math
import numpy as np
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch_geometric.data import HeteroData
from torch_cluster import knn
from torch_geometric.utils import to_undirected
from collections import defaultdict


class DisjointSetUnion:
    """Efficient Union-Find data structure implementation"""

    def __init__(self, size):
        """
        Initialize Union-Find structure
        :param size: Number of elements
        """
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x):
        """Find root with path compression"""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        """Union by rank, returns True if merged"""
        root_x = self.find(x)
        root_y = self.find(y)
        if root_x == root_y:
            return False

        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1
        return True


class GraphBuilder:
    """Graph builder for constructing heterogeneous graphs with intra and inter-class edges"""
    
    def __init__(self, block_size=2048, num_workers=8, num_cuda_streams=8):
        """
        Initialize graph builder
        :param block_size: Block size for parallel computation
        :param num_workers: Number of worker threads
        :param num_cuda_streams: Number of CUDA streams for parallel GPU operations
        """
        self.block_size = block_size
        self.num_workers = num_workers
        self.num_cuda_streams = num_cuda_streams
        # KNN distance thresholds for different tissue types (in pixels)
        self.KNN_threshold = {
            'Tumor': 363,    # 256*sqrt(2)
            'Normal': 1024,  # 256*4
            'Necrotic': 768, # 256*3
            'Stroma': 1024,  # 256*4
            'Immune': 512    # 256*2
        }

    def _create_streams(self):
        """Thread-safe CUDA stream creation"""
        return [torch.cuda.Stream() for _ in range(self.num_cuda_streams)]

    def get_next_stream(self, streams, stream_idx):
        """Get next CUDA stream in round-robin fashion"""
        return streams[stream_idx % len(streams)]

    @staticmethod
    def _find_connected_components(data, node_type: str):
        """
        Find connected components for a specific node type using Union-Find
        :param data: Heterogeneous graph data
        :param node_type: Type of nodes to analyze
        :return: List of components and their center coordinates
        """
        # If no intra-class edges exist, each node is its own component
        if (node_type, "intra", node_type) not in data.edge_types:
            comp_list = [torch.tensor([i]) for i in range(data[node_type].num_nodes)]
            centers = [data[node_type].pos[comp].mean(dim=0) for comp in comp_list]
            return comp_list, torch.stack(centers)

        # Get edge index for intra-class edges
        edge_index = data[node_type, "intra", node_type].edge_index
        num_nodes = data[node_type].x.size(0)

        # Use Union-Find to find connected components
        dsu = DisjointSetUnion(num_nodes)
        for i in range(edge_index.size(1)):
            src, dst = edge_index[:, i]
            dsu.union(src.item(), dst.item())

        # Group nodes by their root
        comp_dict = defaultdict(list)
        for i in range(num_nodes):
            comp_dict[dsu.find(i)].append(i)

        comp_list = list(comp_dict.values())
        # Calculate center coordinates for each component
        centers = [data[node_type].pos[comp].mean(dim=0) for comp in comp_list] \
            if comp_list else torch.empty(0, 2, device=edge_index.device)

        return comp_list, centers

    def _compute_block_topk(self, src_block, dst_block, src_offset, dst_offset, k, stream):
        """
        GPU parallel computation of TopK similarity indices for blocks
        :param src_block: Source node feature block
        :param dst_block: Destination node feature block
        :param src_offset: Global offset for source nodes
        :param dst_offset: Global offset for destination nodes
        :param k: Number of top similarities to keep
        :param stream: CUDA stream for async execution
        :return: List of (similarity, (global_src_idx, global_dst_idx)) tuples
        """
        with torch.cuda.stream(stream), torch.no_grad():
            # Ensure data is on GPU
            src_block = src_block.to("cuda", non_blocking=True)
            dst_block = dst_block.to("cuda", non_blocking=True)

            # Normalize feature vectors
            src_norm = F.normalize(src_block, p=2, dim=1)
            dst_norm = F.normalize(dst_block, p=2, dim=1)

            # Compute cosine similarity matrix
            sim_matrix = torch.mm(src_norm, dst_norm.t())

            # Get TopK indices
            topk_val, topk_idx = torch.topk(
                sim_matrix.flatten(),
                min(10 * k, sim_matrix.numel())
            )

            # Convert to global indices
            global_indices = []
            for idx in topk_idx:
                local_idx = idx.item()
                i = local_idx // dst_block.size(0)
                j = local_idx % dst_block.size(0)
                global_indices.append((
                    sim_matrix[i, j].item(),
                    (src_offset + i, dst_offset + j)
                ))

            # Return to CPU
            return global_indices

    def _process_block_task(self, task, stream):
        """
        Process a single block task for inter-class edge construction
        :param task: Tuple containing source/destination types, components, features
        :param stream: CUDA stream for async execution
        :return: List of selected edges with direction information
        """
        (src_type, dst_type, src_comp, dst_comp,
         src_features, dst_features,
         nodes_per_src_comp, nodes_per_dst_comp) = task

        # Calculate number of edges to keep
        src_size = len(src_comp)
        dst_size = len(dst_comp)
        src_factor = max(min(int(math.sqrt(src_size / nodes_per_src_comp) * nodes_per_src_comp / 9), src_size // 9), 1)
        dst_factor = max(min(int(math.sqrt(dst_size / nodes_per_dst_comp) * nodes_per_dst_comp / 9), dst_size // 9), 1)
        K = min(src_factor * dst_factor, 10000)

        # Prepare global candidate edge container
        all_candidates = []

        # Block-wise similarity computation
        for i in range(0, len(src_comp), self.block_size):
            src_start = i
            src_end = min(i + self.block_size, len(src_comp))
            src_block = src_features[src_start:src_end]

            for j in range(0, len(dst_comp), self.block_size):
                dst_start = j
                dst_end = min(j + self.block_size, len(dst_comp))
                dst_block = dst_features[dst_start:dst_end]

                # Compute using specified CUDA stream
                block_candidates = self._compute_block_topk(
                    src_block,
                    dst_block,
                    src_start,
                    dst_start,
                    K,
                    stream
                )
                all_candidates.extend(block_candidates)

        # Process candidate edges
        if not all_candidates:
            return []

        # Global sorting to select TopK candidates
        all_candidates.sort(reverse=True, key=lambda x: x[0])
        topk_candidates = [candidate[1] for candidate in all_candidates[:10 * K]]

        # Randomly select final edges
        selected_edges = []

        if topk_candidates:
            # Randomly select K forward edges
            if len(topk_candidates) > K:
                forward_indices = np.random.choice(
                    len(topk_candidates),
                    K,
                    replace=False
                )
            else:
                forward_indices = range(len(topk_candidates))

            for idx in forward_indices:
                i, j = topk_candidates[idx]
                selected_edges.append((
                    src_comp[i],
                    dst_comp[j],
                    'forward'
                ))
                selected_edges.append((
                    dst_comp[j],
                    src_comp[i],
                    'reverse'
                ))

        return selected_edges

    def _process_node_type(self, data, node_type, return_dict):
        """
        Process single node type for component analysis
        :param data: Heterogeneous graph data
        :param node_type: Type of nodes to process
        :param return_dict: Shared dictionary for multiprocessing results
        """
        components, centers = self._find_connected_components(data, node_type)
        # Get features (ensure on CPU)
        features = data[node_type].x.cpu()

        # Collect connected component features
        comp_features = []
        for comp in components:
            comp_features.append(features[torch.as_tensor(comp, dtype=torch.long)].clone().detach())
        return_dict[node_type] = {
            'components': components,
            'features': comp_features
        }

    def _parallel_component_analysis(self, data):
        """
        Multi-process parallel processing of connected components
        :param data: Heterogeneous graph data
        :return: Dictionary containing components and features for each node type
        """
        manager = mp.Manager()
        return_dict = manager.dict()

        processes = []
        for node_type in data.node_types:
            p = mp.Process(
                target=self._process_node_type,
                args=(data, node_type, return_dict)
            )
            processes.append(p)
            p.start()

        for p in processes:
            p.join()

        return dict(return_dict)

    def intra_edge_pre_process(self, data: HeteroData) -> HeteroData:
        """
        Build intra-class edges using KNN algorithm
        :param data: Heterogeneous graph data
        :return: Graph with intra-class edges added
        """
        # Iterate through all node types in the graph
        for node_type in data.node_types:
            if node_type == 'Others':
                continue

            # Get coordinate information for current node type
            coords = data[node_type].pos  # [num_nodes, 2] Node coordinate matrix
            num_nodes = coords.shape[0]   # Number of nodes of current type

            # Skip if less than 2 nodes (cannot build edges)
            if num_nodes < 2:
                continue

            # Build edges using k-nearest neighbors algorithm (k <= num_nodes-1, max 4)
            edge_index = knn(coords, coords, k=min(4, num_nodes - 1), num_workers=2)
            # edge_index: [2, num_edges] Edge index matrix with source and target node indices

            # Calculate Euclidean distance between nodes
            dist = torch.norm(coords[edge_index[0]] - coords[edge_index[1]], p=2, dim=1)
            # dist: [num_edges] Length of each edge

            # Filter out self-loops (edges with distance 0) and apply distance threshold
            valid = (dist > 0) & (dist < self.KNN_threshold[node_type])
            edge_index = edge_index[:, valid]
            edge_index = to_undirected(edge_index)
            
            # Skip if no valid edges
            if edge_index.size(1) == 0:
                continue

            # Store edge index in graph data object
            data[f"{node_type}", "intra", f"{node_type}"].edge_index = edge_index

        return data

    def inter_edge_pre_process(self, data: HeteroData, meta_paths) -> HeteroData:
        """
        Build inter-class edges using multi-process component analysis and GPU parallel computation
        :param data: Heterogeneous graph data
        :param meta_paths: List of meta-paths defining inter-class relationships
        :return: Graph with inter-class edges added
        """
        # Use multi-processing to get connected components
        comp_result = self._parallel_component_analysis(data)

        comp_data = {}
        nodes_per_type_comp = {}
        for node_type, result in comp_result.items():
            comps = result['components']
            comp_data[node_type] = {
                'components': comps,
                'features': result['features']
            }
            if comps:
                avg_size = sum(len(comp) for comp in comps) / len(comps)
                nodes_per_type_comp[node_type] = avg_size

        streams = self._create_streams()
        # Prepare tasks
        tasks = []
        processed_meta_paths = []
        for edge_type in meta_paths:
            src_type, rel, dst_type = edge_type
            if rel != 'inter' or src_type not in comp_data or dst_type not in comp_data:
                continue

            data[edge_type].edge_index = torch.tensor([], dtype=torch.long, device="cuda")
            data[dst_type, rel, src_type].edge_index = torch.tensor([], dtype=torch.long, device="cuda")

            if (dst_type, rel, src_type) in processed_meta_paths:
                continue
            else:
                processed_meta_paths.append(edge_type)

            src_comps = comp_data[src_type]['components']
            dst_comps = comp_data[dst_type]['components']
            src_features = comp_data[src_type]['features']
            dst_features = comp_data[dst_type]['features']

            for src_idx, src_comp in enumerate(src_comps):
                for dst_idx, dst_comp in enumerate(dst_comps):
                    tasks.append((
                        src_type, dst_type,
                        src_comp, dst_comp,
                        src_features[src_idx],
                        dst_features[dst_idx],
                        nodes_per_type_comp[src_type],
                        nodes_per_type_comp[dst_type]
                    ))

        # Parallel processing using thread pool
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_to_task = {}
            stream_counter = 0
            for task in tasks:
                stream = self.get_next_stream(streams, stream_counter)
                stream_counter += 1  # Get stream object
                future = executor.submit(
                    self._process_block_task,
                    task,
                    stream  # Pass stream object
                )
                future_to_task[future] = task

            # Collect results
            for future in concurrent.futures.as_completed(future_to_task):
                edge_list = future.result()
                src_type, dst_type, src_comp, dst_comp, _, _, _, _ = future_to_task[future]

                # Add edges to graph data
                for src_idx, dst_idx, edge_dir in edge_list:
                    if edge_dir == 'forward':
                        edge_key = (src_type, 'inter', dst_type)
                    else:  # reverse
                        edge_key = (dst_type, 'inter', src_type)

                    new_edge = torch.tensor([[src_idx], [dst_idx]], dtype=torch.long, device="cuda")
                    data[edge_key].edge_index = torch.cat([
                        data[edge_key].edge_index,
                        new_edge
                    ], dim=1)

        # Synchronize all CUDA streams
        torch.cuda.synchronize()
        return data