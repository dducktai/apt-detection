import pickle
import re
from collections import Counter, defaultdict
import numpy as np
from typing import Dict, List, Tuple

# Mapping từ operation sang edge_type
OPERATION_MAP = {
    'accept': 0, 'change_principal': 1, 'clone': 2, 'close': 3, 'connect': 4,
    'create': 5, 'delete': 6, 'execute': 7, 'exit': 8, 'fork': 9,
    'link': 10, 'load': 11, 'map': 12, 'modify': 13, 'open': 14,
    'protect': 15, 'read': 16, 'receive': 17, 'rename': 18, 'send': 19,
    'update': 20, 'write': 21
}

def normalize_timestamps(edges: List[dict]) -> List[dict]:
    """Normalize timestamps to range [0,1]"""
    timestamps = [edge['timestamp'] for edge in edges]
    min_time = min(timestamps)
    max_time = max(timestamps)
    time_range = max_time - min_time
    
    for edge in edges:
        edge['timestamp_normalized'] = (edge['timestamp'] - min_time) / time_range if time_range != 0 else 0
    
    return edges

def calculate_operation_frequencies(nodes: Dict, edges: List[dict]) -> Dict:
    """Calculate frequency of operations for each node"""
    # Frequency as source node
    src_freq = defaultdict(lambda: defaultdict(int))
    # Frequency as destination node
    dst_freq = defaultdict(lambda: defaultdict(int))
    
    for edge in edges:
        src = edge['src']
        dst = edge['dst']
        op = edge['operation']
        
        src_freq[src][op] += 1
        dst_freq[dst][op] += 1
    
    # Add frequencies to node features
    for node_id in nodes:
        nodes[node_id]['out_op_freq'] = dict(src_freq[node_id])
        nodes[node_id]['in_op_freq'] = dict(dst_freq[node_id])
        
        # Calculate total in/out degree
        nodes[node_id]['out_degree'] = sum(src_freq[node_id].values())
        nodes[node_id]['in_degree'] = sum(dst_freq[node_id].values())
    
    return nodes

def create_temporal_features(edges: List[dict]) -> Tuple[List[dict], Dict]:
    """Create temporal features for edges and nodes"""
    # Sort edges by timestamp
    sorted_edges = sorted(edges, key=lambda x: x['timestamp'])
    
    # Calculate time intervals between operations
    edge_intervals = defaultdict(list)
    last_time = defaultdict(int)
    
    for edge in sorted_edges:
        src = edge['src']
        timestamp = edge['timestamp']
        
        # Calculate interval from last operation
        if last_time[src]:
            interval = timestamp - last_time[src]
            edge_intervals[src].append(interval)
            edge['time_since_last_op'] = interval
        else:
            edge['time_since_last_op'] = 0
            
        last_time[src] = timestamp
    
    # Calculate statistics for each node
    temporal_stats = {}
    for node_id, intervals in edge_intervals.items():
        if intervals:
            temporal_stats[node_id] = {
                'mean_interval': np.mean(intervals),
                'std_interval': np.std(intervals) if len(intervals) > 1 else 0,
                'max_interval': max(intervals),
                'min_interval': min(intervals)
            }
    
    return sorted_edges, temporal_stats

def parse_graph_file(input_file: str, output_file: str):
    """Parse graph file with enhanced features"""
    nodes = {}
    edges = []
    mode = ''
    node_type_counter = Counter()
    edge_op_counter = Counter()

    # Parse basic structure
    with open(input_file, 'r') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            if line == 'Nodes:':
                mode = 'node'
                continue

            if line == 'Edges:':
                mode = 'edge'
                continue

            if mode == 'node':
                try:
                    match = re.match(r"([A-F0-9-]+)\s+(\{.*\})", line)
                    if match:
                        uuid, attr_str = match.groups()
                        attr_dict = eval(attr_str)
                        type_name = attr_dict.get('type_name', 'UNKNOWN')
                        node_info = {
                            'node_name': attr_dict['node_name'],
                            'type_id': int(attr_dict['type_id']),
                            'type_name': type_name,
                            'label': int(attr_dict.get('label', 0))
                        }
                        nodes[uuid] = node_info
                        node_type_counter[type_name] += 1
                    else:
                        print(f"[!] Dòng node không đúng định dạng (line {line_num}): {line}")
                except Exception as e:
                    print(f"[!] Lỗi khi parse node (line {line_num}): {line}")
                    raise e

            elif mode == 'edge':
                try:
                    match = re.match(r"([A-F0-9-]+)\s*->\s*([A-F0-9-]+)\s+(\{.*\})", line)
                    if match:
                        src, dst, attr_str = match.groups()
                        attr_dict = eval(attr_str)
                        operation = attr_dict.get('operation')
                        timestamp = int(attr_dict.get('timestamp', 0))
                        edge_op_counter[operation] += 1
                        if operation in OPERATION_MAP:
                            edge_type = OPERATION_MAP[operation]
                            edges.append({
                                'src': src,
                                'dst': dst,
                                'edge_type': edge_type,
                                'timestamp': timestamp,
                                'operation': operation
                            })
                        else:
                            print(f"[!] Operation không hợp lệ tại line {line_num}: {operation}")
                    else:
                        print(f"[!] Dòng edge không đúng định dạng (line {line_num}): {line}")
                except Exception as e:
                    print(f"[!] Lỗi khi parse edge (line {line_num}): {line}")
                    raise e

    # Enhance the graph with additional features
    print("\n[+] Đang tạo features phong phú...")
    
    # 1. Normalize timestamps
    edges = normalize_timestamps(edges)
    
    # 2. Calculate operation frequencies
    nodes = calculate_operation_frequencies(nodes, edges)
    
    # 3. Create temporal features
    edges, temporal_stats = create_temporal_features(edges)
    
    # 4. Add temporal stats to nodes
    for node_id, stats in temporal_stats.items():
        nodes[node_id].update(stats)
      # 5. Enrich node features with advanced MAGNN-compatible features
    nodes = create_advanced_node_features(nodes, edges)

    # Print statistics
    print(f"[+] Tổng số node: {len(nodes)}")
    print(f"[+] Tổng số edge: {len(edges)}")

    print("\n[+] Thống kê loại node (type_name):")
    for type_name, count in node_type_counter.most_common():
        print(f"  - {type_name}: {count}")

    print("\n[+] Thống kê loại operation (edge):")
    for op, count in edge_op_counter.most_common():
        mapped = "✅" if op in OPERATION_MAP else "❌"
        print(f"  - {op}: {count} {mapped}")

    # Additional statistics
    print("\n[+] Feature Statistics:")
    print(f"  - Số lượng features cho mỗi node: {len(next(iter(nodes.values())))} features")
    print("  - Features bao gồm:")
    for key in next(iter(nodes.values())).keys():
        print(f"    + {key}")

    # Save enhanced graph
    with open(output_file, 'wb') as f:
        pickle.dump({
            'nodes': nodes, 
            'edges': edges,
            'metadata': {
                'num_node_types': len(node_type_counter),
                'num_edge_types': len(OPERATION_MAP),
                'features': list(next(iter(nodes.values())).keys())
            }
        }, f)

    print(f"\n[✓] Đã lưu graph với features phong phú vào {output_file}")

def enrich_node_features(nodes: Dict) -> Dict:
    """Add more features to nodes"""
    for node_id, node in nodes.items():
        # One-hot encoding for node type
        type_id = node['type_id']
        node['type_onehot'] = [1 if i == type_id else 0 for i in range(10)]  # Assuming max 10 types
        
        # Activity features
        node['total_operations'] = node['out_degree'] + node['in_degree']
        
        # Operation type diversity (number of unique operations)
        unique_ops = set(node['out_op_freq'].keys()) | set(node['in_op_freq'].keys())
        node['operation_diversity'] = len(unique_ops)
        
        # Most frequent operation
        all_freq = defaultdict(int)
        for op, freq in node['out_op_freq'].items():
            all_freq[op] += freq
        for op, freq in node['in_op_freq'].items():
            all_freq[op] += freq
        
        node['most_frequent_op'] = max(all_freq.items(), key=lambda x: x[1])[0] if all_freq else None
        
    return nodes

def create_advanced_node_features(nodes: Dict, edges: List[dict]) -> Dict:
    """Create advanced features for nodes following MAGNN paper requirements
    
    This function creates comprehensive node features including:
    - Structural features (degree, centrality measures)
    - Temporal features (activity patterns)
    - Content features (node name embeddings)
    - Behavioral features (operation patterns)
    """
    
    # Calculate structural features
    calculate_operation_frequencies(nodes, edges)
    
    # 1. Temporal Activity Features
    node_activity = defaultdict(list)
    for edge in edges:
        node_activity[edge['src']].append(edge['timestamp_normalized'])
        node_activity[edge['dst']].append(edge['timestamp_normalized'])
    
    # 2. Content-based Features from node names
    for node_id, node_data in nodes.items():
        node_name = node_data['node_name']
        
        # Name-based features
        name_features = extract_name_features(node_name)
        node_data.update(name_features)
        
        # Temporal activity features
        if node_id in node_activity:
            activities = node_activity[node_id]
            node_data.update({
                'activity_mean': np.mean(activities),
                'activity_std': np.std(activities) if len(activities) > 1 else 0,
                'activity_count': len(activities),
                'activity_span': max(activities) - min(activities) if len(activities) > 1 else 0
            })
        else:
            node_data.update({
                'activity_mean': 0, 'activity_std': 0, 
                'activity_count': 0, 'activity_span': 0
            })
        
        # Operation diversity
        in_ops = set(node_data.get('in_op_freq', {}).keys())
        out_ops = set(node_data.get('out_op_freq', {}).keys())
        node_data.update({
            'in_op_diversity': len(in_ops),
            'out_op_diversity': len(out_ops),
            'total_op_diversity': len(in_ops | out_ops)
        })
    
    return nodes

def extract_name_features(node_name: str) -> Dict:
    """Extract features from node name"""
    features = {}
    
    # Basic string features
    features['name_length'] = len(node_name)
    features['has_path_separator'] = 1 if ('/' in node_name or '\\' in node_name) else 0
    features['has_extension'] = 1 if '.' in node_name.split('/')[-1] else 0
    features['is_uuid'] = 1 if re.match(r'^[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}$', node_name) else 0
    features['is_ip_address'] = 1 if re.match(r'^\d+\.\d+\.\d+\.\d+', node_name) else 0
    
    # Path depth for file objects
    if features['has_path_separator']:
        features['path_depth'] = len([p for p in node_name.split('/') if p])
        features['is_system_path'] = 1 if any(sys_path in node_name for sys_path in 
                                            ['/bin/', '/usr/', '/lib/', '/etc/', '/var/', '/dev/', '/proc/', '/sys/']) else 0
        features['is_tmp_path'] = 1 if '/tmp/' in node_name else 0
        features['is_home_path'] = 1 if '/home/' in node_name else 0
    else:
        features['path_depth'] = 0
        features['is_system_path'] = 0
        features['is_tmp_path'] = 0
        features['is_home_path'] = 0
    
    # File extension analysis
    if features['has_extension']:
        extension = node_name.split('.')[-1].lower()
        features['is_executable'] = 1 if extension in ['exe', 'bin', 'sh', 'py', 'pl'] else 0
        features['is_config_file'] = 1 if extension in ['conf', 'cfg', 'ini', 'xml', 'json'] else 0
        features['is_log_file'] = 1 if extension in ['log', 'txt'] else 0
        features['is_library'] = 1 if extension in ['so', 'dll', 'dylib'] else 0
    else:
        features['is_executable'] = 0
        features['is_config_file'] = 0
        features['is_log_file'] = 0
        features['is_library'] = 0
    
    return features

if __name__ == '__main__':
    parse_graph_file('data/graph.txt', 'data/parsed_graph_data.pkl')
