import os
import pickle
import json
import torch
import random
import numpy as np
import time
from tqdm import tqdm
from collections import defaultdict, Counter, deque
from torch.utils.data import Dataset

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
    with open(path, 'r', encoding='utf-8') as f:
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

def validate_metapath_structure(path, metapath, type_mask, edge_types, adjacency, edge_indices, debug=False):
    """
    Kiểm tra chặt chẽ cấu trúc của một path có khớp với metapath định nghĩa không
    
    Args:
        path: List các node indices trong path
        metapath: List các node types định nghĩa metapath
        type_mask: Tensor chứa type của mỗi node
        edge_types: List các edge types cho mỗi bước
        adjacency: Dictionary mapping edge type to adjacency tensor
        edge_indices: List các edge indices trong path
        debug: Bật/tắt debug logging
        
    Returns:
        (bool, str): (is_valid, error_message)
    """
    if len(path) != len(metapath):
        return False, f"Độ dài path ({len(path)}) khác với độ dài metapath ({len(metapath)})"
        
    if len(edge_indices) != len(edge_types):
        return False, f"Số lượng edges ({len(edge_indices)}) khác với số lượng edge types ({len(edge_types)})"
    
    # Kiểm tra node types
    for i, (node, expected_type) in enumerate(zip(path, metapath)):
        actual_type = type_mask[node].item()
        if actual_type != expected_type:
            return False, f"Node {i} (idx={node}) có type {actual_type}, khác với type mong đợi {expected_type}"
    
    # Kiểm tra edge types
    for i, (edge_idx, valid_types) in enumerate(zip(edge_indices, edge_types)):
        # Tìm edge type từ edge_idx
        edge_type = None
        for et in valid_types:
            if edge_idx < adjacency[et].shape[1]:
                edge_type = et
                break
                
        if edge_type not in valid_types:
            return False, f"Edge {i} có type {edge_type}, không nằm trong valid types {valid_types}"
            
        # Kiểm tra edge có kết nối đúng 2 node không
        src = adjacency[edge_type][0][edge_idx].item()
        dst = adjacency[edge_type][1][edge_idx].item()
        if src != path[i] or dst != path[i+1]:
            return False, f"Edge {i} không kết nối đúng nodes: {src}->{dst}, path: {path[i]}->{path[i+1]}"
    
    return True, ""

def find_metapath_instances_enhanced(adjacency, metapath, edge_types, type_mask, nodes, labels, max_neighbors=20, benign_ratio=0.3):
    """Tìm instances của metapath từ cả malicious và benign nodes với proper weighting
    
    Args:
        adjacency: Dict mapping edge type to adjacency tensor (2 x E)
        metapath: List of node types defining the metapath pattern
        edge_types: List of edge types connecting the nodes in metapath
        type_mask: Tensor containing the type of each node
        nodes: Dict chứa thông tin nodes
        labels: Tensor chứa label của các node (0: benign, 1: malicious)
        max_neighbors: Số lượng neighbors tối đa cho mỗi node
        benign_ratio: Tỷ lệ benign instances so với malicious instances
    
    Returns:
        Tuple (metapath_instances, edge_type_instances, instance_weights, instance_labels)
    """
    if len(metapath) < 2 or len(edge_types) < 1:
        return [], [], [], []  # Trả về tuple rỗng với weights và labels
    
    # OPTIMIZATION 1: Giảm mạnh max_neighbors và target instances
    max_neighbors = min(max_neighbors, 20)
    max_instances_per_metapath = 100000
    max_start_nodes_per_type = 800000  # Tăng lại để capture đủ malicious nodes
    
    first_type = metapath[0]
    malicious_start_candidates = []
    benign_start_candidates = []
    
    # Thu thập cả malicious và benign start nodes (với shuffling để tránh bias)
    all_indices = list(range(len(type_mask)))
    random.shuffle(all_indices)  # Shuffle để tránh bias theo thứ tự dataset
    
    for i in all_indices:
        node_type = type_mask[i]
        label = labels[i]
        
        if node_type.item() == first_type:
            if label.item() == 1:  # Malicious
                malicious_start_candidates.append(i)
                if len(malicious_start_candidates) >= max_start_nodes_per_type:
                    break
            elif label.item() == 0:  # Benign
                benign_start_candidates.append(i)
                if len(benign_start_candidates) >= int(max_start_nodes_per_type * benign_ratio):
                    break
    
    if not malicious_start_candidates and not benign_start_candidates:
        return [], [], [], []
    
    # Cân bằng số lượng instances
    num_malicious = len(malicious_start_candidates)
    num_benign = min(len(benign_start_candidates), int(num_malicious * benign_ratio))
    
    # Random sample để cân bằng
    random.shuffle(benign_start_candidates)
    selected_benign = benign_start_candidates[:num_benign]
    
    # Combine start nodes với labels
    start_nodes_with_labels = []
    for node in malicious_start_candidates:
        start_nodes_with_labels.append((node, 1))  # (node_id, is_malicious)
    for node in selected_benign:
        start_nodes_with_labels.append((node, 0))  # (node_id, is_benign)
    
    # Shuffle để tránh bias
    random.shuffle(start_nodes_with_labels)
    
    print(f"     Candidates: {len(malicious_start_candidates)} malicious, {len(benign_start_candidates)} benign")
    print(f"     Selected: {len(malicious_start_candidates)} malicious + {len(selected_benign)} benign = {len(start_nodes_with_labels)} nodes")
    
    # OPTIMIZATION 4: Pre-build efficient graph structure
    relevant_edge_types = set()
    for et_list in edge_types:
        if isinstance(et_list, list):
            relevant_edge_types.update(et_list)
        else:
            relevant_edge_types.add(et_list)
    
    graph = defaultdict(list)
    for edge_type in relevant_edge_types:
        if edge_type in adjacency and adjacency[edge_type].shape[1] > 0:
            edge_tensor = adjacency[edge_type]
            src_nodes = edge_tensor[0].tolist()
            dst_nodes = edge_tensor[1].tolist()
            
            for src, dst in zip(src_nodes, dst_nodes):
                graph[src].append((dst, edge_type, 0))
    
    # OPTIMIZATION 5: Pre-sample neighbors
    for node_id in graph:
        if len(graph[node_id]) > max_neighbors:
            graph[node_id] = random.sample(graph[node_id], max_neighbors)
    
    # OPTIMIZATION 6: Find instances with proper weighting
    seen_instances = set()
    metapath_instances = []
    edge_type_instances = []
    instance_weights = []
    instance_labels = []
    
    for start_idx, (start_node, node_label) in enumerate(start_nodes_with_labels):
        if len(metapath_instances) >= max_instances_per_metapath:
            break
        
        found = _find_path_iterative(start_node, metapath, edge_types, type_mask, graph, seen_instances)
        
        if found:
            path, path_edge_types = found
            metapath_instances.append(path)
            edge_type_instances.append(path_edge_types)
            
            # Calculate instance weight based on rarity and type
            instance_weight = calculate_instance_weight(path, node_label, labels, benign_ratio)
            instance_weights.append(instance_weight)
            instance_labels.append(node_label)  # 0: benign, 1: malicious
    
    malicious_count = sum(1 for label in instance_labels if label == 1)
    benign_count = sum(1 for label in instance_labels if label == 0)
    print(f"     Result: {len(metapath_instances)} instances ({malicious_count} malicious, {benign_count} benign)")
    
    return metapath_instances, edge_type_instances, instance_weights, instance_labels

def calculate_instance_weight(path, start_label, all_labels, benign_ratio):
    """Calculate weight for an instance based on rarity and maliciousness"""
    # Base weight từ start node label
    base_weight = 1.0 if start_label == 1 else benign_ratio  # Malicious có weight cao hơn
    
    # Bonus weight dựa trên path composition
    malicious_nodes_in_path = 0
    for node_id in path:
        if node_id < len(all_labels) and all_labels[node_id].item() == 1:
            malicious_nodes_in_path += 1
    
    # Path với nhiều malicious nodes có weight cao hơn
    path_maliciousness_ratio = malicious_nodes_in_path / len(path)
    maliciousness_bonus = 1.0 + path_maliciousness_ratio
    
    # Final weight
    final_weight = base_weight * maliciousness_bonus
    
    return final_weight

def _find_path_iterative(start_node, metapath, edge_types, type_mask, graph, seen_instances):
    """Fast iterative path finding - thay thế recursive DFS"""
    # Stack cho iterative search: (current_path, current_edge_types)
    stack = [([start_node], [])]
    
    while stack:
        current_path, current_edge_types = stack.pop()
            
        # Check if we found complete path
        if len(current_path) == len(metapath):
            path_tuple = tuple(current_path)
            if path_tuple not in seen_instances:
                # Quick validation
                valid = True
                for i, node in enumerate(current_path):
                    if type_mask[node].item() != metapath[i]:
                        valid = False
                        break
                        
                if valid and len(current_edge_types) == len(edge_types):
                    # Quick edge type validation
                    for i, edge_type in enumerate(current_edge_types):
                        expected = edge_types[i]
                        if isinstance(expected, list):
                            if edge_type not in expected:
                                valid = False
                                break
                        else:
                            if edge_type != expected:
                                valid = False
                            break
                    
                    if valid:
                        seen_instances.add(path_tuple)
                        return current_path, current_edge_types
            continue
        
        # Extend path
        if len(current_path) < len(metapath):
            current_node = current_path[-1]
            next_type = metapath[len(current_path)]
            
            # Get limited neighbors
            neighbors = graph.get(current_node, [])
            for next_node, edge_type, _ in neighbors:
                if (next_node not in current_path and 
                    type_mask[next_node].item() == next_type):
                    
                    new_path = current_path + [next_node]
                    new_edge_types = current_edge_types + [edge_type]
                    stack.append((new_path, new_edge_types))
                    
                    # Limit stack size để tránh memory explosion
                    if len(stack) > 10000:
                        break
            
            # Early termination nếu stack quá lớn
            if len(stack) > 10000:
                break
    
    return None

def create_feature_tensors_from_parsed_nodes(nodes):
    """
    Chuyển đổi features từ parse.py thành tensor format cho MAGNN
    Tối ưu: Chỉ tạo features relevant cho từng node type
    
    NOTE: Sử dụng parse.py features thay vì utils/feature_engineering.py vì:
    - Parse.py: Data-driven features từ actual content + temporal/structural analysis
    - Feature_engineering.py: Nhiều phantom features không có trong data (is_long_running, high_cpu_usage, etc.)
    - Parse.py có temporal features từ edge analysis: activity_mean, activity_std, etc.
    - Parse.py có structural features từ graph analysis: in_degree, out_degree, etc.
    """
    from collections import defaultdict
    
    # Group nodes by type
    nodes_by_type = defaultdict(list)
    
    for node_id, node_data in nodes.items():
        type_id = node_data['type_id']
        nodes_by_type[type_id].append(node_data)
    
    # Convert to tensors for each type
    feature_tensors = {}
    
    for type_id, node_list in nodes_by_type.items():
        if not node_list:
                continue
            
        type_name = node_list[0]['type_name']
        print(f"  Processing {type_name} nodes: {len(node_list)} nodes")
        
        # Extract type-specific features
        feature_matrix = []
        
        for node_data in node_list:
            features = []
            
            # 1. Common features for all types (12 features)
            common_keys = [
                'type_id',  # Core
                'in_degree', 'out_degree', 'total_operations', 'operation_diversity',  # Structural
                'activity_mean', 'activity_std', 'activity_count', 'activity_span',  # Temporal
                'in_op_diversity', 'out_op_diversity', 'total_op_diversity'  # Behavioral
            ]
            
            for key in common_keys:
                features.append(float(node_data.get(key, 0)))
            
            # 2. Type-specific features
            if type_name == 'FILE':
                # FILE specific features (32 features total)
                file_keys = [
                    # Host & Type (10)
                    'host_id_0', 'host_id_1', 'host_id_2',
                    'type_0', 'type_1', 'type_2', 'type_3', 'type_4', 'type_5', 'type_6',
                    # Path features (7)
                    'path_depth', 'has_extension', 'is_system_path', 'is_tmp_path', 
                    'is_home_path', 'is_executable', 'is_library',
                    # Permission features (8) - key ones only
                    'perm_12', 'perm_5', 'perm_0', 'perm_4',  # 644, 755, 777, 1777
                    'has_setuid', 'has_setgid', 'is_world_writable', 'is_world_readable',
                    # OS features (2)
                    'is_linux', 'is_windows'
                ]
                
            elif type_name == 'PROCESS':
                # PROCESS specific features (25 features total)
                process_keys = [
                    # PID features (6)
                    'cid_norm', 'cid_category', 'is_low_pid', 'is_high_pid', 'is_system_pid', 'is_user_pid',
                    # Parent features (4)
                    'has_parent', 'is_system_parent', 'is_user_parent', 'is_privileged_parent',
                    # Principal features (4)
                    'has_principal', 'is_system_principal', 'is_user_principal', 'is_privileged_principal',
                    # CMD features (7)
                    'has_cmd', 'cmd_length', 'num_args', 'has_absolute_path',
                    'is_windows_cmd', 'is_linux_cmd', 'is_system32',
                    # OS features (2)
                    'is_linux', 'is_windows',
                    # Combined features (2)
                    'has_parent_and_principal', 'is_system_pid_linux'
                ]
                
            elif type_name == 'MEMORY':
                # MEMORY specific features (22 features total)
                memory_keys = [
                    # Address features (5)
                    'memory_address_norm', 'is_page_aligned', 'is_kernel_space', 'is_user_space', 'is_low_memory',
                    # Size features (5)
                    'size_norm', 'size_category', 'is_page_size', 'is_huge_page', 'is_tiny_allocation',
                    # Base object features (4)
                    'has_base_object', 'is_system_base', 'is_user_base', 'base_object_category',
                    # Properties features (6)
                    'tgid_norm', 'is_system_tgid', 'is_user_tgid',
                    'is_mapped', 'is_readable', 'is_writable',
                    # OS features (1)
                    'is_linux',
                    # Combined feature (1)
                    'is_kernel_readable'
                ]
                
            elif type_name == 'FLOW':
                # FLOW specific features (28 features total)
                flow_keys = [
                    # Local address features (5)
                    'local_addr_0', 'local_addr_1', 'local_addr_2',  # Key addresses
                    'is_local_ip', 'is_local_domain',
                    # Local port features (5)
                    'local_port_norm', 'is_local_well_known', 'is_local_privileged',
                    'is_local_http', 'is_local_https',
                    # Remote address features (6)
                    'is_remote_ipv4', 'is_remote_private', 'is_remote_loopback',
                    'is_remote_multicast', 'remote_ip_octet1', 'is_remote_domain',
                    # Remote port features (5)
                    'remote_port_norm', 'is_remote_well_known', 'is_remote_privileged',
                    'is_remote_http', 'is_remote_https',
                    # Protocol features (5)
                    'protocol_norm', 'is_tcp', 'is_udp', 'is_icmp', 'is_transport_protocol',
                    # Combined features (2)
                    'is_http', 'is_https'
                ]
            else:
                # Default for unknown types
                file_keys = process_keys = memory_keys = flow_keys = []
            
            # Extract type-specific features
            type_keys = locals().get(f'{type_name.lower()}_keys', [])
            for key in type_keys:
                value = node_data.get(key, 0)
                features.append(float(value) if isinstance(value, (int, float)) else 0.0)
            
            feature_matrix.append(features)
        
        # Convert to tensor
        if feature_matrix:
            feature_tensor = torch.tensor(feature_matrix, dtype=torch.float32)
            feature_tensors[type_id] = feature_tensor
            
            # Detailed feature count
            common_count = 12
            type_specific_count = len(feature_matrix[0]) - common_count
            total_count = len(feature_matrix[0])
            
            print(f"    Created tensor: {feature_tensor.shape}")
            print(f"    Features breakdown: {common_count} common + {type_specific_count} {type_name}-specific = {total_count} total")
    
    return feature_tensors

def build_dataset_from_metapaths(parsed_data_path, metapath_config_path, output_path, benign_ratio=0.4, max_branches=20, for_prediction=False):
    print("\n=== BẮT ĐẦU XÂY DỰNG DATASET ===")
    if for_prediction:
        print("(Chế độ PREDICTION - sẽ dự đoán TẤT CẢ nodes trong file)")
    print("Đang tải dữ liệu đã parse...")
    parsed_data = load_pickle(parsed_data_path)
    
    print("\nĐang tải cấu hình metapath...")
    metapath_config = load_metapath_config(metapath_config_path)
    
    metapaths = metapath_config['metapaths']
    etypes_lists = metapath_config['etypes_lists']
    
    nodes = parsed_data['nodes']
    edges = parsed_data['edges']
    
    print("\n[1/6] Tạo node mapping...")
    node_id_map = {nid: idx for idx, nid in enumerate(nodes.keys())}
    num_nodes = len(node_id_map)
    
    print("[2/6] Tạo type mask và labels...")
    node_type_ids = []
    labels = []
    node_features = defaultdict(list)  # Group features by node type
    
    for nid in nodes.keys():
        node_info = nodes[nid]
        node_type = node_info['type_name']
        node_type_id = node_info['type_id']
        
        # Add to type mask and labels
        node_type_ids.append(node_type_id)
        labels.append(node_info['label'])
        
        # Group features by node type
        node_features[node_type].append(node_info)
    
    type_mask = torch.tensor(node_type_ids, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)

    print("[3/6] Sử dụng enhanced features từ parse.py...")
    
    # Memory usage estimation
    estimated_memory_mb = num_nodes * 40 * 4 / (1024 * 1024)  # 40 features * 4 bytes per float
    print(f"  Estimated memory usage: {estimated_memory_mb:.1f} MB cho features")
    
    if estimated_memory_mb > 1000:  # > 1GB
        print(f"  ⚠️ Warning: Large dataset detected. Consider reducing features hoặc batch processing.")
    
    # Sử dụng features đã được tạo sẵn trong parse.py (tránh trích xuất 2 lần)
    # Tạo feature tensors từ parsed nodes
    feature_tensors_dict = create_feature_tensors_from_parsed_nodes(nodes)
    
    # Convert to list format expected by MAGNN
    features_list = []
    node_types = set(node_type_ids)
    max_type_id = max(node_types) if node_types else 0
    
    # Use mapping từ metapath config nếu có
    if 'node_type_mapping' in metapath_config:
        node_type_mapping = metapath_config['node_type_mapping']
        # Convert string keys to int cho id_to_type_name
        id_to_type_name = {int(k): v for k, v in node_type_mapping.items()}
        type_name_to_id = {v: int(k) for k, v in node_type_mapping.items()}
        print("  Using node type mapping from metapath config")
        print(f"  Available mappings: {id_to_type_name}")
    else:
        # Create mappings từ data
        type_name_to_id = {
            'FILE': 0,
            'PROCESS': 1,
            'MEMORY': 2,
            'FLOW': 3
        }
        id_to_type_name = {v: k for k, v in type_name_to_id.items()}
        print("  Using default node type mapping")
        print(f"  Available mappings: {id_to_type_name}")
    
    # Initialize features_list với proper size
    features_list = [None] * (max_type_id + 1)
    
    # Debug: Print feature statistics từ parsed features
    print("\nFeature statistics per node type (from parse.py):")
    for type_id, features in feature_tensors_dict.items():
        if type_id <= max_type_id:
            features_list[type_id] = features
            type_name = id_to_type_name.get(type_id, f"Unknown_{type_id}")
            print(f"  {type_name}:")
            print(f"    - Shape: {features.shape}")
            print(f"    - Feature count: {features.shape[1]} (includes temporal + structural + content)")
            print(f"    - Node count: {features.shape[0]}")
        else:
            print(f"  Warning: Type ID {type_id} exceeds max_type_id {max_type_id}")
    
    # Create ordered feature list
    for type_id in range(max_type_id + 1):
        if features_list[type_id] is None:
            # Create empty tensor for missing types
            if feature_tensors_dict:
                # Use the feature dimension from the first available tensor
                first_tensor = next(iter(feature_tensors_dict.values()))
                feature_dim = first_tensor.shape[1]
            else:
                feature_dim = 100  # Match our feature extraction
            features_list[type_id] = torch.empty((0, feature_dim))
            print(f"  Type {type_id}: Empty tensor with shape (0, {feature_dim})")
    
    # Remove None entries
    features_list = [f for f in features_list if f is not None]
    
    print("[4/6] Tạo edge lists theo type...")
    edge_lists = defaultdict(list)
    edge_timestamps = defaultdict(list)  # Lưu timestamps cho mỗi edge type
    edge_type_counter = Counter()
    
    for edge in edges:
        src_id = edge['src']
        dst_id = edge['dst']
        edge_type = edge.get('edge_type', 0)  # Default to edge_type 0
        timestamp = edge.get('timestamp', 0)  # Lấy timestamp từ edge
        
        if src_id in node_id_map and dst_id in node_id_map:
            src_idx = node_id_map[src_id]
            dst_idx = node_id_map[dst_id]
            edge_lists[edge_type].append((src_idx, dst_idx))
            edge_timestamps[edge_type].append(timestamp)
            edge_type_counter[edge_type] += 1
    
    # Convert edge timestamps to tensors
    edge_timestamps = {k: torch.tensor(v, dtype=torch.long) for k, v in edge_timestamps.items()}
    
    print("\nThống kê edge types:")
    for edge_type, count in edge_type_counter.most_common():
        print(f"  Edge type {edge_type}: {count} cạnh")
    
    # Create adjacency tensor for each edge type
    adjacency = {}
    for edge_type, edge_list in edge_lists.items():
        if edge_list:
            src_nodes, dst_nodes = zip(*edge_list)
            
            # Validation: Check indices are within bounds
            max_src = max(src_nodes)
            max_dst = max(dst_nodes)
            if max_src >= num_nodes or max_dst >= num_nodes:
                print(f"  ⚠️ Warning: Edge type {edge_type} has nodes beyond num_nodes ({num_nodes})")
                print(f"    Max src: {max_src}, Max dst: {max_dst}")
                # Filter out invalid edges
                valid_edges = [(s, d) for s, d in edge_list if s < num_nodes and d < num_nodes]
                if valid_edges:
                    src_nodes, dst_nodes = zip(*valid_edges)
                    adjacency[edge_type] = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
                    print(f"    Fixed: Kept {len(valid_edges)}/{len(edge_list)} valid edges")
                else:
                    adjacency[edge_type] = torch.zeros((2, 0), dtype=torch.long)
                    print(f"    No valid edges for type {edge_type}")
            else:
                adjacency[edge_type] = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        else:
            adjacency[edge_type] = torch.zeros((2, 0), dtype=torch.long)
    
    print("\n[5/6] Tìm metapath instances...")
    metapath_instances = []
    metapath_edge_types = []
    metapath_weights = []  # Thêm weights
    metapath_labels = []   # Thêm labels
    metapath_stats = defaultdict(int)
    
    # Validation: Check if we have enough metapaths
    if len(metapaths) == 0:
        print("  ❌ Error: Không có metapath nào được định nghĩa")
        raise ValueError("Metapath config rỗng")
    
    # Create node type name mapping for readable output
    type_names = {0: 'FILE', 1: 'PROCESS', 2: 'MEMORY', 3: 'FLOW'}
    
    for idx, (metapath, etypes) in enumerate(zip(metapaths, etypes_lists)):
        try:
            # Readable metapath display
            metapath_display = ' → '.join([type_names.get(t, f'Type_{t}') for t in metapath])
            print(f"  [{idx+1}/{len(metapaths)}] {metapath_display}:")
            
            # Validate metapath format
            if not metapath or not etypes:
                print(f"    ⚠️ Skipping invalid metapath")
                metapath_instances.append([])
                metapath_edge_types.append([])
                metapath_weights.append([])
                metapath_labels.append([])
                continue
                
            instances, edge_types, weights, instance_labels = find_metapath_instances_enhanced(
                adjacency, metapath, etypes, type_mask, nodes, labels,
                max_neighbors=20,  # Giảm từ 20 xuống 8
                benign_ratio=0.4
            )
            
            if instances:
                metapath_instances.append(instances)
                metapath_edge_types.append(edge_types)
                metapath_weights.append(weights)
                metapath_labels.append(instance_labels)
                
                # Statistics với breakdown
                metapath_key = f"{'->'.join([str(t) for t in metapath])}"
                metapath_stats[metapath_key] = len(instances)
            else:
                print(f"    ⚠️ Không tìm thấy instance nào")
                metapath_instances.append([])
                metapath_edge_types.append([])
                metapath_weights.append([])
                metapath_labels.append([])
                
        except Exception as e:
            print(f"    ❌ Lỗi: {str(e)}")
            metapath_instances.append([])
            metapath_edge_types.append([])
            metapath_weights.append([])
            metapath_labels.append([])
    
    # Final validation
    total_instances = sum(len(instances) for instances in metapath_instances)
    total_malicious = sum(sum(1 for label in labels if label == 1) for labels in metapath_labels)
    total_benign = sum(sum(1 for label in labels if label == 0) for labels in metapath_labels)
    
    if total_instances == 0:
        print("  ❌ Warning: Không tìm thấy instance nào cho tất cả metapaths!")
    else:
        ratio = total_malicious/(total_benign+1e-6)
        print(f"\n  📊 SUMMARY: {total_instances} total instances ({total_malicious} malicious, {total_benign} benign, ratio: {ratio:.2f})")
    
    # Tạo train/val/test splits (chỉ cho training, prediction sẽ dùng tất cả nodes)
    if for_prediction:
        print("\n[6/6] Chế độ prediction - Sẽ dự đoán TẤT CẢ nodes...")
        # Cho prediction, tạo dummy splits (không sử dụng thực tế)
        all_indices = list(range(num_nodes))
        train_idx = torch.tensor(all_indices, dtype=torch.long)  # Dummy, không dùng
        val_idx = torch.tensor([], dtype=torch.long)             # Empty
        test_idx = torch.tensor([], dtype=torch.long)            # Empty
        print(f"  Tổng số nodes sẽ được predict: {num_nodes}")
    else:
        print("\n[6/6] Tạo train/val/test splits...")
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
    
    # Create dataset dictionary với weights và labels
    dataset = {
        'features_list': features_list,
        'type_mask': type_mask,
        'edge_lists': dict(edge_lists),
        'labels': labels,
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'metapath_instances': metapath_instances,
        'metapath_weights': metapath_weights,      # NEW: Instance weights
        'metapath_labels': metapath_labels,        # NEW: Instance labels
        'metapaths': metapaths,
        'etypes_lists': etypes_lists,
        'metadata': {
            'num_nodes': num_nodes,
            'num_edge_types': len(edge_lists),
            'num_metapaths': len(metapaths),
            'node_type_mapping': id_to_type_name,
            'feature_dims': [f.shape[1] for f in features_list],
            'for_prediction': for_prediction,
            'train_size': len(train_idx),
            'val_size': len(val_idx),
            'test_size': len(test_idx),
            'total_instances': total_instances,
            'malicious_instances': total_malicious,
            'benign_instances': total_benign
        }
    }
    
    # Save dataset
    save_pickle(dataset, output_path)
    print(f"\nĐã lưu dataset vào {output_path}")
    
    print("\n=== THỐNG KÊ DATASET ===")
    print(f"Số lượng nodes: {num_nodes}")
    print(f"Số lượng edge types: {len(edge_lists)}")
    print(f"Số lượng metapaths: {len(metapaths)}")
    if for_prediction:
        print(f"Chế độ: PREDICTION - TẤT CẢ {num_nodes} nodes sẽ được dự đoán")
    else:
        print(f"Phân chia Train/Val/Test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    
    print("\nThống kê số lượng MALICIOUS instances theo metapath:")
    total_instances = 0
    for metapath_key, count in metapath_stats.items():
        print(f"  {metapath_key}: {count} malicious instances")
        total_instances += count
    
    print(f"\nTổng số malicious instances: {total_instances}")
    
    print("\nKích thước features theo node type:")
    for type_id, dim in enumerate(dataset['metadata']['feature_dims']):
        type_name = id_to_type_name.get(type_id, f"Unknown_{type_id}")
        print(f"  {type_name}: {dim} features")
    
    print("=== HOÀN THÀNH XÂY DỰNG DATASET ===\n")
    
    return dataset

class TargetNodeDataset(Dataset):
    """Dataset for target node indices used in prediction"""
    
    def __init__(self, node_indices):
        """
        Args:
            node_indices: List of node indices to predict
        """
        self.node_indices = node_indices
    
    def __len__(self):
        return len(self.node_indices)
    
    def __getitem__(self, idx):
        return self.node_indices[idx]

if __name__ == "__main__":
    # Set random seed
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Paths
    parsed_data_path = "data/parsed_graph_data.pkl"
    metapath_config_path = "data/MAGNN_format/metapath_enhanced.json"  # Use enhanced config
    output_path = "data/magnn_dataset_enhanced.pkl"
    
    # Build dataset chỉ với malicious instances (benign_ratio sẽ không được sử dụng)
    build_dataset_from_metapaths(parsed_data_path, metapath_config_path, output_path, 
                                benign_ratio=0.0, max_branches=20)