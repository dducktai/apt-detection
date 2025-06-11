# -*- coding: utf-8 -*-
"""
Advanced Feature Engineering for APT Detection
Implements proper node content transformation following MAGNN paper
"""

import torch
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any
import pickle

class NodeFeatureEngineer:
    """Advanced feature engineering for nodes following MAGNN requirements"""
    
    def __init__(self):
        # Định nghĩa mapping cho từng loại node
        self.node_type_mapping = {
            'SUBJECT_PROCESS': 0,
            'SRCSINK_UNKNOWN': 1, 
            'NetFlowObject': 2,
            'UnnamedPipeObject': 3,
            'FILE_OBJECT_UNIX_SOCKET': 4,
            'FILE_OBJECT_FILE': 5,
            'MemoryObject': 6,
            'FILE_OBJECT_CHAR': 7,
            'FILE_OBJECT_DIR': 8,
            'FILE_OBJECT_LINK': 9,
            'FILE_OBJECT_BLOCK': 10
        }
        
        # Feature dimensions for each node type
        self.feature_dims = {
            'SUBJECT_PROCESS': 32,
            'FILE_OBJECT_FILE': 28,
            'FILE_OBJECT_DIR': 24,
            'FILE_OBJECT_CHAR': 20,
            'FILE_OBJECT_UNIX_SOCKET': 24,
            'MemoryObject': 16,
            'NetFlowObject': 20,
            'UnnamedPipeObject': 16,
            'FILE_OBJECT_LINK': 20,
            'FILE_OBJECT_BLOCK': 20,
            'SRCSINK_UNKNOWN': 12
        }
        
        # Operation frequency vectors cho từng node type
        self.operation_types = [
            'accept', 'change_principal', 'clone', 'close', 'connect',
            'create', 'delete', 'execute', 'exit', 'fork',
            'link', 'load', 'map', 'modify', 'open',
            'protect', 'read', 'receive', 'rename', 'send',
            'update', 'write'
        ]
        
    def create_node_features(self, nodes: Dict) -> Dict[str, torch.Tensor]:
        """Create features for each node type
        
        Returns:
            Dict mapping node_type_name to feature tensor [num_nodes_of_type, feature_dim]
        """
        # Group nodes by type
        nodes_by_type = defaultdict(list)
        for node_id, node_data in nodes.items():
            type_name = node_data['type_name']
            nodes_by_type[type_name].append((node_id, node_data))
        
        feature_tensors = {}
        
        for type_name, node_list in nodes_by_type.items():
            print(f"  Processing {len(node_list)} nodes of type {type_name}")
            
            # Extract features based on node type
            if type_name == 'SUBJECT_PROCESS':
                features = self._extract_process_features(node_list)
            elif type_name.startswith('FILE_OBJECT'):
                features = self._extract_file_features(node_list, type_name)
            elif type_name == 'NetFlowObject':
                features = self._extract_network_features(node_list)
            elif type_name == 'MemoryObject':
                features = self._extract_memory_features(node_list)
            else:
                features = self._extract_generic_features(node_list, type_name)
            
            feature_tensors[type_name] = torch.FloatTensor(features)
            
        return feature_tensors
        
    def extract_node_name_features(self, node_name: str, node_type: str) -> List[float]:
        """
        Trích xuất đặc trưng từ node_name
        """
        features = []
        
        # Basic string features
        features.append(len(node_name))  # Length of name
        features.append(node_name.count('/'))  # Path depth for files
        features.append(node_name.count('.'))  # Extensions/dots
        features.append(node_name.count('-'))  # Hyphens (UUIDs)
        
        # File-specific features
        if 'FILE_OBJECT' in node_type:
            # Common system paths (security relevance)
            system_paths = ['/tmp', '/dev', '/proc', '/sys', '/etc', '/lib', '/usr']
            features.extend([1.0 if path in node_name else 0.0 for path in system_paths])
            
            # Suspicious file patterns
            suspicious_patterns = ['.so', 'lib', 'cache', 'tmp', 'lock']
            features.extend([1.0 if pattern in node_name else 0.0 for pattern in suspicious_patterns])
            
            # File extension analysis
            common_exts = ['.txt', '.log', '.conf', '.so', '.exe']
            features.extend([1.0 if ext in node_name else 0.0 for ext in common_exts])
        else:
            # Pad with zeros for non-file objects  
            features.extend([0.0] * 17)
            
        # Process-specific features
        if node_type == 'SUBJECT_PROCESS':
            # Common process names
            common_processes = ['sshd', 'firefox', 'bash', 'python', 'java', 'systemd']
            features.extend([1.0 if proc in node_name else 0.0 for proc in common_processes])
        else:
            features.extend([0.0] * 6)
            
        # Network-specific features  
        if node_type == 'NetFlowObject':
            # IP address pattern detection
            is_ip = '.' in node_name and ':' in node_name
            features.append(1.0 if is_ip else 0.0)
            
            # Localhost detection
            is_localhost = '127.0.0.1' in node_name or 'localhost' in node_name
            features.append(1.0 if is_localhost else 0.0)
        else:
            features.extend([0.0] * 2)
            
        return features
    
    def create_operation_frequency_vector(self, node_data: Dict) -> List[float]:
        """
        Tạo vector tần suất operations cho node
        """
        # Combine in và out operation frequencies
        in_freq = node_data.get('in_op_freq', {})
        out_freq = node_data.get('out_op_freq', {})
        
        # Tạo frequency vector
        freq_vector = []
        for op in self.operation_types:
            total_freq = in_freq.get(op, 0) + out_freq.get(op, 0)
            freq_vector.append(float(total_freq))
            
        # Normalize
        total = sum(freq_vector)
        if total > 0:
            freq_vector = [f / total for f in freq_vector]
            
        return freq_vector
    
    def create_temporal_features(self, node_data: Dict) -> List[float]:
        """
        Tạo đặc trưng temporal cho node
        """
        features = []
        
        # Basic temporal stats
        features.append(node_data.get('mean_interval', 0.0))
        features.append(node_data.get('std_interval', 0.0))
        features.append(node_data.get('max_interval', 0.0))
        features.append(node_data.get('min_interval', 0.0))
        
        # Activity features
        features.append(float(node_data.get('in_degree', 0)))
        features.append(float(node_data.get('out_degree', 0)))
        features.append(float(node_data.get('total_operations', 0)))
        features.append(float(node_data.get('operation_diversity', 0)))
        
        return features
    
    def create_node_features(self, nodes: Dict[str, Dict]) -> Dict[int, torch.Tensor]:
        """
        Tạo feature matrix cho từng node type
        Implements Node Content Transformation từ MAGNN paper
        
        Returns:
            Dict mapping node_type_id -> feature_matrix (num_nodes_of_type x feature_dim)
        """
        # Group nodes by type
        nodes_by_type = defaultdict(list)
        node_features_by_type = defaultdict(list)
        
        for node_id, node_data in nodes.items():
            type_id = node_data['type_id']
            type_name = node_data['type_name']
            node_name = node_data['node_name']
            
            # Extract comprehensive features
            name_features = self.extract_node_name_features(node_name, type_name)
            op_freq_features = self.create_operation_frequency_vector(node_data)
            temporal_features = self.create_temporal_features(node_data)
            
            # Type one-hot encoding
            type_onehot = [0.0] * len(self.node_type_mapping)
            if type_name in self.node_type_mapping:
                type_onehot[self.node_type_mapping[type_name]] = 1.0
            
            # Label feature (for reference, not used in unsupervised)
            label_feature = [float(node_data.get('label', 0))]
            
            # Combine all features
            all_features = (name_features + op_freq_features + 
                          temporal_features + type_onehot + label_feature)
            
            nodes_by_type[type_id].append(node_id)
            node_features_by_type[type_id].append(all_features)
        
        # Convert to tensors
        feature_tensors = {}
        for type_id, features_list in node_features_by_type.items():
            if features_list:
                feature_matrix = torch.tensor(features_list, dtype=torch.float32)
                feature_tensors[type_id] = feature_matrix
                print(f"Node type {type_id}: {feature_matrix.shape[0]} nodes, "
                      f"{feature_matrix.shape[1]} features")
            
        return feature_tensors
    
    def save_features(self, feature_tensors: Dict, output_path: str):
        """Lưu features vào file"""
        with open(output_path, 'wb') as f:
            pickle.dump(feature_tensors, f)
        print(f"Features saved to {output_path}")

    def _extract_process_features(self, node_list: List) -> np.ndarray:
        """Extract features for process nodes"""
        features = []
        
        for node_id, node_data in node_list:
            feature_vector = []
            
            # Basic features
            feature_vector.extend([
                node_data.get('in_degree', 0),
                node_data.get('out_degree', 0),
                node_data.get('total_op_diversity', 0),
                node_data.get('in_op_diversity', 0),
                node_data.get('out_op_diversity', 0)
            ])
            
            # Activity features
            feature_vector.extend([
                node_data.get('activity_mean', 0),
                node_data.get('activity_std', 0),
                node_data.get('activity_count', 0),
                node_data.get('activity_span', 0)
            ])
            
            # Name-based features
            feature_vector.extend([
                node_data.get('name_length', 0),
                node_data.get('has_path_separator', 0),
                node_data.get('is_executable', 0),
                node_data.get('path_depth', 0)
            ])
            
            # Operation frequency features (top 18 most common operations)
            common_ops = ['read', 'write', 'open', 'close', 'execute', 'fork', 
                         'create', 'modify', 'delete', 'load', 'map', 'send', 
                         'receive', 'connect', 'clone', 'exit', 'rename', 'update']
            
            out_freq = node_data.get('out_op_freq', {})
            in_freq = node_data.get('in_op_freq', {})
            
            for op in common_ops:
                feature_vector.append(out_freq.get(op, 0))
                feature_vector.append(in_freq.get(op, 0))
            
            # Pad or truncate to fixed size
            target_dim = self.feature_dims['SUBJECT_PROCESS']
            if len(feature_vector) > target_dim:
                feature_vector = feature_vector[:target_dim]
            else:
                feature_vector.extend([0] * (target_dim - len(feature_vector)))
            
            features.append(feature_vector)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_file_features(self, node_list: List, type_name: str) -> np.ndarray:
        """Extract features for file objects"""
        features = []
        target_dim = self.feature_dims.get(type_name, 24)
        
        for node_id, node_data in node_list:
            feature_vector = []
            
            # Basic structural features
            feature_vector.extend([
                node_data.get('in_degree', 0),
                node_data.get('out_degree', 0),
                node_data.get('total_op_diversity', 0)
            ])
            
            # File-specific features
            feature_vector.extend([
                node_data.get('name_length', 0),
                node_data.get('has_extension', 0),
                node_data.get('path_depth', 0),
                node_data.get('is_system_path', 0),
                node_data.get('is_tmp_path', 0),
                node_data.get('is_home_path', 0),
                node_data.get('is_executable', 0),
                node_data.get('is_config_file', 0),
                node_data.get('is_log_file', 0),
                node_data.get('is_library', 0)
            ])
            
            # Activity features
            feature_vector.extend([
                node_data.get('activity_mean', 0),
                node_data.get('activity_std', 0),
                node_data.get('activity_count', 0)
            ])
            
            # Common file operations
            file_ops = ['read', 'write', 'open', 'close', 'create', 'modify', 'delete', 'load']
            out_freq = node_data.get('out_op_freq', {})
            in_freq = node_data.get('in_op_freq', {})
            
            for op in file_ops:
                feature_vector.append(out_freq.get(op, 0) + in_freq.get(op, 0))
            
            # Pad or truncate
            if len(feature_vector) > target_dim:
                feature_vector = feature_vector[:target_dim]
            else:
                feature_vector.extend([0] * (target_dim - len(feature_vector)))
            
            features.append(feature_vector)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_network_features(self, node_list: List) -> np.ndarray:
        """Extract features for network objects"""
        features = []
        target_dim = self.feature_dims['NetFlowObject']
        
        for node_id, node_data in node_list:
            feature_vector = []
            
            # Basic features
            feature_vector.extend([
                node_data.get('in_degree', 0),
                node_data.get('out_degree', 0),
                node_data.get('total_op_diversity', 0),
                node_data.get('is_ip_address', 0)
            ])
            
            # Network-specific operations
            net_ops = ['send', 'receive', 'connect', 'accept', 'close']
            out_freq = node_data.get('out_op_freq', {})
            in_freq = node_data.get('in_op_freq', {})
            
            for op in net_ops:
                feature_vector.extend([
                    out_freq.get(op, 0),
                    in_freq.get(op, 0)
                ])
            
            # Activity patterns
            feature_vector.extend([
                node_data.get('activity_mean', 0),
                node_data.get('activity_count', 0),
                node_data.get('activity_span', 0)
            ])
            
            # Pad or truncate
            if len(feature_vector) > target_dim:
                feature_vector = feature_vector[:target_dim]
            else:
                feature_vector.extend([0] * (target_dim - len(feature_vector)))
            
            features.append(feature_vector)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_memory_features(self, node_list: List) -> np.ndarray:
        """Extract features for memory objects"""
        features = []
        target_dim = self.feature_dims['MemoryObject']
        
        for node_id, node_data in node_list:
            feature_vector = []
            
            # Basic features
            feature_vector.extend([
                node_data.get('in_degree', 0),
                node_data.get('out_degree', 0),
                node_data.get('total_op_diversity', 0),
                node_data.get('is_uuid', 0)
            ])
            
            # Memory operations
            mem_ops = ['map', 'protect', 'read', 'write']
            out_freq = node_data.get('out_op_freq', {})
            in_freq = node_data.get('in_op_freq', {})
            
            for op in mem_ops:
                feature_vector.extend([
                    out_freq.get(op, 0),
                    in_freq.get(op, 0)
                ])
            
            # Pad or truncate
            if len(feature_vector) > target_dim:
                feature_vector = feature_vector[:target_dim]
            else:
                feature_vector.extend([0] * (target_dim - len(feature_vector)))
            
            features.append(feature_vector)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_generic_features(self, node_list: List, type_name: str) -> np.ndarray:
        """Extract generic features for other node types"""
        features = []
        target_dim = self.feature_dims.get(type_name, 12)
        
        for node_id, node_data in node_list:
            feature_vector = []
            
            # Basic features
            feature_vector.extend([
                node_data.get('in_degree', 0),
                node_data.get('out_degree', 0),
                node_data.get('total_op_diversity', 0),
                node_data.get('name_length', 0),
                node_data.get('activity_count', 0),
                node_data.get('is_uuid', 0)
            ])
            
            # Pad or truncate
            if len(feature_vector) > target_dim:
                feature_vector = feature_vector[:target_dim]
            else:
                feature_vector.extend([0] * (target_dim - len(feature_vector)))
            
            features.append(feature_vector)
        
        return np.array(features, dtype=np.float32)
    
def enhance_metapath_definitions():
    """
    Cải thiện định nghĩa metapath cho APT detection
    Dựa trên domain knowledge về APT behaviors
    """
    
    # APT-relevant metapaths
    apt_metapaths = {
        "metapaths": [
            # Process-centric behaviors
            [0, 0],  # Process -> Process (execution chain)
            [0, 5, 0],  # Process -> File -> Process (file access)
            [0, 6, 0],  # Process -> Memory -> Process (memory operations)
            [0, 2, 0],  # Process -> Network -> Process (network communication)
            [0, 3, 0],  # Process -> Pipe -> Process (IPC)
            
            # File-centric behaviors
            [5, 0, 5],  # File -> Process -> File (file operations chain)
            [5, 0, 2],  # File -> Process -> Network (data exfiltration)
            [5, 0, 6],  # File -> Process -> Memory (loading/mapping)
            
            # Network-centric behaviors  
            [2, 0, 5],  # Network -> Process -> File (download/drop)
            [2, 0, 0],  # Network -> Process -> Process (remote execution)
            
            # Memory-centric behaviors
            [6, 0, 6],  # Memory -> Process -> Memory (memory manipulation)
            [6, 0, 5],  # Memory -> Process -> File (memory dump)
            
            # Complex APT behaviors
            [0, 5, 0, 2],  # Process -> File -> Process -> Network (staging)
            [2, 0, 5, 0],  # Network -> Process -> File -> Process (dropper)
            [0, 2, 0, 5]   # Process -> Network -> Process -> File (C&C)
        ],
        
        "etypes_lists": [
            # Process execution patterns
            [[7]],  # execute
            [[14, 16], [21, 13]],  # open->read, write->modify  
            [[12], [16]],  # map, read
            [[4], [17]],  # connect, receive
            [[5], [17]],  # create, receive
            
            # File operation patterns
            [[16, 14], [7], [21, 13]],  # read/open -> execute -> write/modify
            [[16, 14], [7], [4, 19]],   # read/open -> execute -> connect/send
            [[16, 14], [7], [12]],      # read/open -> execute -> map
            
            # Network operation patterns  
            [[17], [7], [21, 5]],       # receive -> execute -> write/create
            [[17], [7], [7]],           # receive -> execute -> execute
            
            # Memory operation patterns
            [[12], [7], [12]],          # map -> execute -> map  
            [[12], [7], [21]],          # map -> execute -> write
            
            # Complex APT patterns
            [[14, 16], [7], [4], [19]], # open/read -> execute -> connect -> send
            [[17], [7], [21, 5], [14]], # receive -> execute -> write/create -> open
            [[4], [17], [7], [21]]      # connect -> receive -> execute -> write
        ],
        
        "descriptions": [
            "Process execution chain",
            "Process file access", 
            "Process memory operations",
            "Process network communication",
            "Process IPC communication",
            "File operation chain",
            "Data exfiltration pattern",
            "File loading pattern", 
            "Malware download pattern",
            "Remote execution pattern",
            "Memory manipulation",
            "Memory dumping",
            "Data staging pattern",
            "Dropper execution pattern", 
            "C&C communication pattern"
        ]
    }
    
    return apt_metapaths

if __name__ == "__main__":
    # Test the feature engineering
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "create_metapaths":
        # Tạo enhanced metapath configuration
        enhanced_metapaths = enhance_metapath_definitions()
        
        output_path = "data/MAGNN_format/metapath_enhanced.json"
        with open(output_path, 'w') as f:
            import json
            json.dump(enhanced_metapaths, f, indent=2)
        print(f"Enhanced metapaths saved to {output_path}")
    else:
        # Test feature engineering
        print("Testing node feature engineering...")
        
        # Load parsed data
        with open("data/parsed_graph_data.pkl", 'rb') as f:
            parsed_data = pickle.load(f)
        
        # Create feature engineer
        engineer = NodeFeatureEngineer()
        
        # Create enhanced features
        feature_tensors = engineer.create_node_features(parsed_data['nodes'])
        
        # Save enhanced features
        engineer.save_features(feature_tensors, "data/MAGNN_format/enhanced_features.pkl")
