import os.path
import pandas as pd
import torch
from torch.utils.data import Sampler
import numpy as np
from torch_geometric.data import HeteroData
from tqdm import tqdm
from torch.utils.data import Dataset


class IndicesSampler(Sampler):
    """Custom sampler for sampling data in specified index order"""
    
    def __init__(self, indices):
        """
        Initialize the sampler
        :param indices: List of sampling indices
        """
        super().__init__()
        self.indices = indices

    def __iter__(self):
        """Return iterator of indices"""
        return iter(self.indices)

    def __len__(self):
        """Return sampler length"""
        return len(self.indices)


class SAIDDataset(Dataset):
    """TCGA dataset class for SAID model with heterogeneous graph construction and caching"""
    
    def __init__(self, config, graph_builder, metadata, state="train"):
        """
        Initialize the dataset
        :param config: Configuration dictionary containing feature path, coordinates path, type path, etc.
        :param graph_builder: Graph builder object
        :param metadata: Metadata information for graph construction
        :param state: Dataset state, 'train', 'test', or None (all data)
        """
        super().__init__()
        # Set data paths
        self.features_path = str(config['egfr_feat_path'])  # Feature file path
        self.coords_path = str(config['egfr_coords_path'])  # Coordinates file path
        self.node_type_path = str(config['egfr_type_path'])  # Node type file path
        
        # Read corresponding CSV data file based on state parameter
        if state is not None:
            self.slide_data = pd.read_csv(config[f"egfr_{state}_"+'csv_path'], low_memory=False)
        else:
            self.slide_data = pd.read_csv(config['all_csv_path'], low_memory=False)
        
        # Handle cross-validation fold information
        if "fold" in self.slide_data.columns:
            self.fold_num = self.slide_data["fold"].max() + 1  # Calculate number of folds
            self.groups = self.slide_data.groupby("fold").groups  # Save data indices for each fold
        
        # Initialize graph builder and cache
        self.graph_builder = graph_builder
        self.cache_dir = config['cache_dir']
        self.metadata = metadata
        os.makedirs(self.cache_dir, exist_ok=True)  # Create cache directory
        
        # Preload all graph data into cache
        self.cached_graphs = {}
        for idx in tqdm(range(len(self.slide_data)), desc="Preloading graph data"):
            slide_id = self.slide_data.loc[idx, "Slice ID"].replace(".", "")  # Get slide ID and remove dots
            cache_path = os.path.join(self.cache_dir, f"{slide_id}_graph.pt")
            if os.path.exists(cache_path):
                # Load directly if cache exists
                self.cached_graphs[slide_id] = torch.load(cache_path, weights_only=False, map_location='cpu')
            else:
                # Otherwise build graph and save to cache
                graph = self._build_graph(idx)
                torch.save(graph, cache_path)
                self.cached_graphs[slide_id] = graph

    def __len__(self):
        """Return dataset size"""
        return len(self.slide_data)

    def __getitem__(self, idx):
        """
        Get graph data and slide ID by index
        :param idx: Data index
        :return: Tuple of (heterogeneous graph data, slide ID)
        """
        slide_id = self.slide_data.loc[idx, "Slice ID"].replace(".", "")
        return self.cached_graphs[slide_id], slide_id

    def _build_graph(self, idx):
        """
        Build heterogeneous graph for a single slide
        :param idx: Data index
        :return: Constructed heterogeneous graph
        """
        # Get slide ID
        slide_id = self.slide_data.loc[idx, "Slice ID"].replace(".", "")
        
        # Load coordinates information
        coords_dict = torch.load(
            os.path.join(self.features_path, slide_id + "_coordinates.pth"),
            weights_only=False
        )
        
        # Load feature information
        features = torch.load(
            os.path.join(self.features_path, slide_id + "_features.pth"),
            weights_only=False
        )
        
        # Use coordinates dictionary as grid coordinates
        grid_coords = coords_dict
        
        # Load node type information
        node_type = torch.load(
            os.path.join(self.node_type_path, slide_id.replace(".", "") + "_node_type.pt"),
            weights_only=False
        )
        
        # Get label (mutation status)
        label = self.slide_data.loc[idx, "Mutation Status"]
        
        # Create heterogeneous graph object and build static graph
        graph = HeteroData()
        graph = self._build_static_graph(graph, features, grid_coords, node_type, label)
        return graph.to("cpu")

    def _build_static_graph(self, graph, features, grid_coords, node_type, label):
        """
        Build static heterogeneous graph including node features, normalized positions, and edges
        :param graph: Heterogeneous graph object
        :param features: Node feature matrix
        :param grid_coords: Grid coordinates array
        :param node_type: Node type list
        :param label: Graph label
        :return: Constructed heterogeneous graph
        """
        # Parse node type information: handle both integer and tuple formats
        types, pred = [], []
        for item in node_type:
            if isinstance(item, int):
                types.append(0)  # Integer types are classified as Others
                pred.append(1)
            else:
                types.append(item[0])  # Tuple format: first element is type
                pred.append(item[1])   # Second element is prediction value
        types = torch.tensor(types)
        type_pred = torch.tensor(pred)

        # Convert grid coordinates to pixel coordinates (256 pixels per grid cell, 128 center offset)
        pixel_coords = np.array(grid_coords) * 256 + 128
        
        # Calculate coordinate normalization parameters
        min_coords = np.min(pixel_coords, axis=0)  # Minimum coordinates
        max_coords = np.max(pixel_coords, axis=0)  # Maximum coordinates
        range_coords = max_coords - min_coords
        scale = range_coords.max()  # Unified scaling factor

        # Define 6 tissue type names
        type_names = ['Others', 'Tumor', 'Immune', 'Stroma', 'Necrotic', 'Normal']
        
        # Create nodes for each type (skip Others type)
        for type_id, type_name in enumerate(type_names):
            if type_id == 0:
                continue
            mask = (types == type_id)  # Create type mask
            num_nodes = mask.sum().item()  # Count nodes of this type
            if num_nodes == 0:
                continue  # Skip if no nodes of this type
            
            # Set features and normalized positions for nodes of this type
            graph[type_name].x = torch.FloatTensor(features[mask])
            graph[type_name].pos = torch.FloatTensor((pixel_coords[mask] - min_coords) / scale)

        # Build intra-class edges (edges between nodes of the same type)
        graph = self.graph_builder.intra_edge_pre_process(graph)
        # Build inter-class edges (edges between nodes of different types)
        graph = self.graph_builder.inter_edge_pre_process(graph, self.metadata[1])
        
        # Set graph label
        graph.label = label
        return graph