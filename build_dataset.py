import os
import pickle
import json
import torch
import random
import numpy as np
from tqdm import tqdm
from collections import defaultdict

def load_pickle(path):
    """Load pickle file"""
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_pickle(obj, path):
    """Save object to pickle file"""
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_metapath_config(path):
    """Load metapath configuration from JSON file"""
    with open(path, 'r') as f:
        config = json.load(f)
    
    # Convert metapath_enhanced.json format to the expected format
    if 'metapaths' in config and isinstance(config['metapaths'], dict):
        # This is metapath_enhanced.json format
        metapaths = []
        etypes_lists = []
        descriptions = []
        
        for mp_name, mp_data in config['metapaths'].items():
            metapaths.append(mp_data['node_types'])
            etypes_lists.append(mp_data['edge_types'])
            descriptions.append(mp_data['description'])
        
        config['metapaths'] = metapaths
        config['etypes_lists'] = etypes_lists
        config['descriptions'] = descriptions
    
    return config

def find_metapath_instances(adjacency, metapath, edge_types, type_mask):
    """Find instances of a metapath in the graph
    
    Args:
        adjacency: Dictionary mapping edge type to adjacency tensor (2 x E)
        metapath: List of node types defining the metapath pattern
        edge_types: List of edge types connecting the nodes in metapath
        type_mask: Tensor containing the type of each node
    
    Returns:
        List of metapath instances (each instance is a list of node indices)
    """
    if len(metapath) < 2 or len(edge_types) < 1:
        return []
    
    print(f"Finding instances for metapath: {metapath} with edge types: {edge_types}")
    
    # Start with nodes of first type in metapath
    start_nodes = []
    first_node_type = metapath[0]
    
    # Filter nodes by type
    for i, node_type in enumerate(type_mask):
        if node_type.item() == first_node_type:
            start_nodes.append(i)
    
    if not start_nodes:
        print(f"  Warning: No nodes of type {first_node_type} found")
        return []
    
    # Limit the number of starting nodes for efficiency
    start_nodes = start_nodes[:1000]
    
    # Initialize with paths of length 1 (just the starting nodes)
    paths = [[node] for node in start_nodes]
    
    # Follow the metapath pattern
    for i, edge_type_list in enumerate(edge_types):
        edge_type = edge_type_list[0]  # Use first edge type in the list
        if edge_type not in adjacency:
            print(f"  Warning: Edge type {edge_type} not found in adjacency dict")
            return []
        
        edge_tensor = adjacency[edge_type]
        if edge_tensor.shape[1] == 0:
            print(f"  Warning: No edges of type {edge_type}")
            return []
        
        src_nodes = edge_tensor[0].tolist()
        dst_nodes = edge_tensor[1].tolist()
        
        # Build edge dictionary for fast lookup
        edge_dict = defaultdict(list)
        for src, dst in zip(src_nodes, dst_nodes):
            edge_dict[src].append(dst)
        
        # Extend each path
        new_paths = []
        for path in paths:
            last_node = path[-1]
            next_nodes = edge_dict.get(last_node, [])
            
            # Add new paths with next nodes
            for next_node in next_nodes[:10]:  # Limit branches for efficiency
                new_path = path + [next_node]
                new_paths.append(new_path)
        
        paths = new_paths
        if not paths:
            print(f"  Warning: No valid paths found after step {i+1}")
            return []
    
    print(f"  Found {len(paths)} instances")
    return paths

def build_dataset_from_metapaths(parsed_data_path, metapath_config_path, output_path):
    """Build dataset from metapath configuration
    
    Args:
        parsed_data_path: Path to parsed graph data pickle file
        metapath_config_path: Path to metapath configuration JSON file
        output_path: Path to save the output dataset pickle file
    """
    print(f"Building dataset from {metapath_config_path}...")
    
    # Load data
    print("[1/6] Loading data...")
    parsed_data = load_pickle(parsed_data_path)
    metapath_config = load_metapath_config(metapath_config_path)
    
    metapaths = metapath_config['metapaths']
    etypes_lists = metapath_config['etypes_lists']
      # Extract node and edge information
    nodes = parsed_data['nodes']
    edges = parsed_data['edges']
    
    # Create node mapping (node_id -> index)
    print("[2/6] Creating node mapping...")
    node_id_map = {nid: idx for idx, nid in enumerate(nodes.keys())}
    num_nodes = len(node_id_map)
    
    # Create type mask and labels
    node_type_ids = []
    labels = []
    for nid in nodes.keys():
        node_info = nodes[nid]
        node_type_ids.append(node_info['type_id'])
        labels.append(node_info['label'])
    
    type_mask = torch.tensor(node_type_ids, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)    # Create enhanced features for each node type
    print("[3/6] Creating enhanced features...")
    
    # Import feature engineering module
    import sys
    sys.path.append('.')
    from utils.feature_engineering import NodeFeatureEngineer
    
    # Create feature engineer and extract features
    engineer = NodeFeatureEngineer()
    feature_tensors_dict = engineer.create_node_features(nodes)
    
    # Convert to list format expected by MAGNN
    features_list = []
    node_types = set(node_type_ids)
    max_type_id = max(node_types) if node_types else 0
    
    # Use mapping from metapath config if available
    if 'node_type_mapping' in metapath_config:
        node_type_mapping = metapath_config['node_type_mapping']
        # Convert string keys to int for id_to_type_name
        id_to_type_name = {int(k): v for k, v in node_type_mapping.items()}
        type_name_to_id = {v: int(k) for k, v in node_type_mapping.items()}
        print("  Using node type mapping from metapath config")
        print(f"  Available mappings: {id_to_type_name}")
    else:
        # Create mappings from data
        type_name_to_id = {}
        id_to_type_name = {}
        for node_data in nodes.values():
            type_name = node_data['type_name']
            type_id = int(node_data['type_id'])
            type_name_to_id[type_name] = type_id
            id_to_type_name[type_id] = type_name
        print("  Using node type mapping from data")
    
    # Initialize features_list with proper size
    features_list = [None] * (max_type_id + 1)
    
    # Debug: Print what we have in feature_tensors_dict
    print("  Feature tensors dict keys:", list(feature_tensors_dict.keys()))
    print("  Expected type IDs:", sorted(node_types))
      # Map features from feature_tensors_dict to features_list
    # feature_tensors_dict uses type_id as keys (integers)
    for type_id, features in feature_tensors_dict.items():
        if type_id <= max_type_id:
            features_list[type_id] = features
            type_name = id_to_type_name.get(type_id, f"Unknown_{type_id}")
            print(f"  Type {type_id} ({type_name}): {features.shape}")
        else:
            print(f"  Warning: Type ID {type_id} exceeds max_type_id {max_type_id}")
    
    # Group nodes by type to maintain order
    nodes_by_type = defaultdict(list)
    for idx, type_id in enumerate(node_type_ids):
        nodes_by_type[type_id].append(idx)
      # Create ordered feature list - fix the logic  
    for type_id in range(max_type_id + 1):
        if features_list[type_id] is None:
            # Create empty tensor for missing types
            if feature_tensors_dict:
                # Use the feature dimension from the first available tensor
                first_tensor = next(iter(feature_tensors_dict.values()))
                feature_dim = first_tensor.shape[1]
            else:
                feature_dim = 32  # Default feature dimension
            features_list[type_id] = torch.empty((0, feature_dim))
            print(f"  Type {type_id}: Empty tensor with shape (0, {feature_dim})")
    
    # Remove None entries
    features_list = [f for f in features_list if f is not None]
      # Create edge lists by type
    print("[4/6] Creating edge lists by type...")
    edge_lists = defaultdict(list)
    
    for edge in edges:
        src_id = edge['src']
        dst_id = edge['dst']
        edge_type = edge.get('edge_type', 0)  # Default to edge_type 0
        
        if src_id in node_id_map and dst_id in node_id_map:
            src_idx = node_id_map[src_id]
            dst_idx = node_id_map[dst_id]
            edge_lists[edge_type].append((src_idx, dst_idx))
    
    # Create adjacency tensor for each edge type
    adjacency = {}
    for edge_type, edges in edge_lists.items():
        if edges:
            src_nodes, dst_nodes = zip(*edges)
            adjacency[edge_type] = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        else:
            adjacency[edge_type] = torch.zeros((2, 0), dtype=torch.long)
    
    # Find metapath instances
    print("[5/6] Finding metapath instances...")
    metapath_instances = []
    for metapath, etypes in tqdm(zip(metapaths, etypes_lists), total=len(metapaths)):
        instances = find_metapath_instances(adjacency, metapath, etypes, type_mask)
        metapath_instances.append(instances)
    
    # Split data into train/val/test sets
    print("[6/6] Creating train/val/test splits...")
    # In a real scenario, you might want to use specific nodes (e.g., process nodes)
    indices = list(range(num_nodes))
    random.shuffle(indices)
    
    train_ratio = 0.7
    val_ratio = 0.15
    
    train_size = int(train_ratio * num_nodes)
    val_size = int(val_ratio * num_nodes)
    
    train_idx = torch.tensor(indices[:train_size], dtype=torch.long)
    val_idx = torch.tensor(indices[train_size:train_size+val_size], dtype=torch.long)
    test_idx = torch.tensor(indices[train_size+val_size:], dtype=torch.long)
    
    # Create dataset dictionary
    dataset = {
        'features_list': features_list,
        'type_mask': type_mask,
        'edge_lists': dict(edge_lists),
        'labels': labels,
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'metapath_instances': metapath_instances,
        'metapaths': metapaths,
        'etypes_lists': etypes_lists
    }
    
    # Save dataset
    save_pickle(dataset, output_path)
    print(f"Dataset saved to {output_path}")
    
    # Print statistics
    print("\nDataset statistics:")
    print(f"Number of nodes: {num_nodes}")
    print(f"Number of edge types: {len(edge_lists)}")
    print(f"Number of metapaths: {len(metapaths)}")
    print(f"Train/Val/Test split: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    
    return dataset

if __name__ == "__main__":
    # Set random seed
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Paths
    parsed_data_path = "data/parsed_graph_data.pkl"
    metapath_config_path = "data/MAGNN_format/metapath_enhanced.json"  # Use enhanced config
    output_path = "data/magnn_dataset_enhanced.pkl"
    
    # Build dataset
    build_dataset_from_metapaths(parsed_data_path, metapath_config_path, output_path)
