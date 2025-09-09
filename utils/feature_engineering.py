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
import json
import re
import ipaddress

class NodeFeatureEngineer:
    """Advanced feature engineering for nodes following MAGNN requirements"""
    
    def __init__(self):
        # Định nghĩa mapping cho từng loại node
        self.node_type_mapping = {
            'FILE': 0,
            'PROCESS': 1,
            'MEMORY': 2,
            'FLOW': 3
        }
        
        # Operation frequency vectors cho từng node type
        self.operation_types = [
            'accept', 'change_principal', 'clone', 'close', 'connect',
            'create', 'delete', 'execute', 'exit', 'fork',
            'link', 'load', 'map', 'modify', 'open',
            'protect', 'read', 'receive', 'rename', 'send',
            'update', 'write'
        ]
        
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
            
            # Extract features based on node type (không bao gồm label)
            if type_name == 'FILE':
                # File features (44 features)
                features = [
                    # HostID features (3)
                    float(node_data.get('host_id_0', 0)),  # D2842312-8456-4C8E-ADD6-E2295D0939D3
                    float(node_data.get('host_id_1', 0)),  # 0A00063C-5254-00F0-0D60-000000000070
                    float(node_data.get('host_id_2', 0)),  # E621F964-5A66-0F89-30E0-67ADB2A5EC28
                    
                    # Type features (7)
                    float(node_data.get('type_0', 0)),  # FILE_OBJECT_PEFILE
                    float(node_data.get('type_1', 0)),  # FILE_OBJECT_CHAR
                    float(node_data.get('type_2', 0)),  # FILE_OBJECT_BLOCK
                    float(node_data.get('type_3', 0)),  # FILE_OBJECT_UNIX_SOCKET
                    float(node_data.get('type_4', 0)),  # FILE_OBJECT_FILE
                    float(node_data.get('type_5', 0)),  # FILE_OBJECT_DIR
                    float(node_data.get('type_6', 0)),  # FILE_OBJECT_LINK
                    
                    # Path features (10)
                    float(node_data.get('path_depth', 0)),          # Độ sâu của đường dẫn
                    float(node_data.get('has_extension', 0)),       # Có phần mở rộng
                    float(node_data.get('is_system_path', 0)),      # Đường dẫn hệ thống
                    float(node_data.get('is_tmp_path', 0)),         # Đường dẫn tạm
                    float(node_data.get('is_home_path', 0)),        # Đường dẫn home
                    float(node_data.get('is_config_path', 0)),      # Đường dẫn cấu hình
                    float(node_data.get('is_log_path', 0)),         # Đường dẫn log
                    float(node_data.get('is_executable', 0)),       # File thực thi
                    float(node_data.get('is_config_file', 0)),      # File cấu hình
                    float(node_data.get('is_library', 0)),          # File thư viện
                    
                    # Permission features (19)
                    float(node_data.get('perm_0', 0)),   # 01FF (777)
                    float(node_data.get('perm_1', 0)),   # 01B0 (660)
                    float(node_data.get('perm_2', 0)),   # 01FD (775)
                    float(node_data.get('perm_3', 0)),   # 05FD (2775) [setgid]
                    float(node_data.get('perm_4', 0)),   # 03FF (1777) [sticky]
                    float(node_data.get('perm_5', 0)),   # 01ED (755)
                    float(node_data.get('perm_6', 0)),   # 09ED (4755) [setuid]
                    float(node_data.get('perm_7', 0)),   # 09EC (4754) [setuid]
                    float(node_data.get('perm_8', 0)),   # 01A0 (640)
                    float(node_data.get('perm_9', 0)),   # 07FF (3777) [setgid, sticky]
                    float(node_data.get('perm_10', 0)),  # 01F8 (770)
                    float(node_data.get('perm_11', 0)),  # 01C0 (700)
                    float(node_data.get('perm_12', 0)),  # 01A4 (644)
                    float(node_data.get('perm_13', 0)),  # 01B6 (666)
                    float(node_data.get('perm_14', 0)),  # 016D (555)
                    float(node_data.get('perm_15', 0)),  # 01B4 (664)
                    float(node_data.get('perm_16', 0)),  # 05ED (2755) [setgid]
                    float(node_data.get('perm_17', 0)),  # 07FD (3775) [setgid, sticky]
                    float(node_data.get('perm_18', 0)),  # 0180 (600)
                    
                    # Permission analysis features (3)
                    float(node_data.get('has_setuid', 0)),    # Có setuid bit
                    float(node_data.get('has_setgid', 0)),    # Có setgid bit
                    float(node_data.get('has_sticky', 0)),    # Có sticky bit
                    
                    # OS features (2)
                    float(node_data.get('is_linux', 0)),      # LINUX
                    float(node_data.get('is_windows', 0))     # WINDOWS
                ]
            elif type_name == 'PROCESS':
                # Process features (44 features)
                features = [
                    # CID features (8)
                    float(node_data.get('cid_norm', 0)),          # CID chuẩn hóa [0,1]
                    float(node_data.get('cid_category', 0)),      # Phân loại CID (0-4)
                    float(node_data.get('is_low_pid', 0)),        # PID thấp < 1000
                    float(node_data.get('is_high_pid', 0)),       # PID cao > 24575
                    float(node_data.get('is_system_pid', 0)),     # PID hệ thống
                    float(node_data.get('is_user_pid', 0)),       # PID người dùng
                    float(node_data.get('is_privileged_pid', 0)), # PID đặc quyền
                    float(node_data.get('is_normal_pid', 0)),     # PID thông thường
                    
                    # Parent features (8)
                    float(node_data.get('has_parent', 0)),        # Có process cha
                    float(node_data.get('parent_hash', 0)),       # Hash của parent UUID
                    float(node_data.get('parent_hash_category', 0)), # Phân loại parent
                    float(node_data.get('is_system_parent', 0)),  # Parent là system process
                    float(node_data.get('is_user_parent', 0)),    # Parent là user process
                    float(node_data.get('is_privileged_parent', 0)), # Parent có quyền cao
                    float(node_data.get('is_normal_parent', 0)),  # Parent thông thường
                    float(node_data.get('is_unknown_parent', 0)), # Parent không xác định
                    
                    # Principal features (8)
                    float(node_data.get('has_principal', 0)),     # Có principal
                    float(node_data.get('principal_hash', 0)),    # Hash của principal UUID
                    float(node_data.get('principal_hash_category', 0)), # Phân loại principal
                    float(node_data.get('is_system_principal', 0)), # Principal hệ thống
                    float(node_data.get('is_user_principal', 0)),  # Principal người dùng
                    float(node_data.get('is_privileged_principal', 0)), # Principal đặc quyền
                    float(node_data.get('is_normal_principal', 0)), # Principal thông thường
                    float(node_data.get('is_unknown_principal', 0)), # Principal không xác định
                    
                    # CMD features (14)
                    float(node_data.get('has_cmd', 0)),           # Có lệnh thực thi
                    float(node_data.get('cmd_length', 0)),        # Độ dài lệnh
                    float(node_data.get('num_args', 0)),          # Số lượng tham số
                    float(node_data.get('has_path_separator', 0)), # Có dấu phân cách đường dẫn
                    float(node_data.get('has_absolute_path', 0)), # Có đường dẫn tuyệt đối
                    float(node_data.get('is_windows_cmd', 0)),    # Lệnh Windows
                    float(node_data.get('is_linux_cmd', 0)),      # Lệnh Linux
                    float(node_data.get('is_system32', 0)),       # Trong system32
                    float(node_data.get('is_program_files', 0)),  # Trong Program Files
                    float(node_data.get('is_windows_dir', 0)),    # Trong Windows
                    float(node_data.get('is_appdata', 0)),        # Trong AppData
                    float(node_data.get('has_quotes', 0)),        # Có dấu ngoặc kép
                    float(node_data.get('has_dash_flag', 0)),     # Có flag dạng -
                    float(node_data.get('has_slash_flag', 0)),    # Có flag dạng /
                    
                    # OS features (2)
                    float(node_data.get('is_linux', 0)),          # Hệ điều hành Linux
                    float(node_data.get('is_windows', 0)),        # Hệ điều hành Windows
                    
                    # Combined features (4)
                    float(node_data.get('is_linux_with_linux_cmd', 0)),    # Linux + Linux cmd
                    float(node_data.get('is_windows_with_windows_cmd', 0)), # Windows + Windows cmd
                    float(node_data.get('has_parent_and_principal', 0)),   # Có cả parent và principal
                    float(node_data.get('is_system_pid_linux', 0)),        # System PID trên Linux
                    
                    # New features (9)
                    # 1. Process behavior features
                    float(node_data.get('is_long_running', 0)),     # Process chạy lâu
                    float(node_data.get('is_short_lived', 0)),      # Process chạy ngắn
                    float(node_data.get('is_frequently_forked', 0)), # Process hay fork
                    
                    # 2. Process resource usage
                    float(node_data.get('high_cpu_usage', 0)),      # Sử dụng CPU cao
                    float(node_data.get('high_memory_usage', 0)),   # Sử dụng bộ nhớ cao
                    
                    # 3. Process network activity
                    float(node_data.get('is_network_active', 0)),   # Process có hoạt động mạng
                    float(node_data.get('is_listening', 0)),        # Process đang lắng nghe port
                    
                    # 4. Process security features
                    float(node_data.get('is_privileged_operation', 0)), # Thực hiện thao tác đặc quyền
                    float(node_data.get('is_suspicious_behavior', 0))   # Có hành vi đáng ngờ
                ]
            elif type_name == 'MEMORY':
                # Memory features (44 features)
                features = [
                    # Address features (10)
                    float(node_data.get('memory_address_norm', 0)), # Địa chỉ chuẩn hóa [0,1]
                    float(node_data.get('is_page_aligned', 0)),     # Căn chỉnh theo page
                    float(node_data.get('is_2mb_aligned', 0)),      # Căn chỉnh theo 2MB
                    float(node_data.get('is_1gb_aligned', 0)),      # Căn chỉnh theo 1GB
                    float(node_data.get('is_kernel_space', 0)),     # Vùng kernel
                    float(node_data.get('is_user_space', 0)),       # Vùng user
                    float(node_data.get('is_low_memory', 0)),       # Vùng thấp
                    float(node_data.get('is_high_memory', 0)),      # Vùng cao
                    float(node_data.get('has_high_bits_set', 0)),   # Có bit cao
                    float(node_data.get('has_low_bits_set', 0)),    # Có bit thấp
                    
                    # Size features (8)
                    float(node_data.get('size_norm', 0)),           # Kích thước chuẩn hóa [0,1]
                    float(node_data.get('size_category', 0)),       # Phân loại kích thước
                    float(node_data.get('is_page_size', 0)),        # Kích thước page
                    float(node_data.get('is_huge_page', 0)),        # Huge page
                    float(node_data.get('is_large_page', 0)),       # Large page
                    float(node_data.get('is_tiny_allocation', 0)),  # Cấp phát nhỏ
                    float(node_data.get('is_massive_allocation', 0)), # Cấp phát lớn
                    float(node_data.get('is_normal_allocation', 0)), # Cấp phát thường
                    
                    # Base object features (8)
                    float(node_data.get('base_object_0', 0)),       # Base object thứ nhất
                    float(node_data.get('base_object_1', 0)),       # Base object thứ hai
                    float(node_data.get('has_base_object', 0)),     # Có base object
                    float(node_data.get('is_first_base_object', 0)), # Là base object thứ nhất
                    float(node_data.get('is_second_base_object', 0)), # Là base object thứ hai
                    float(node_data.get('is_unknown_base_object', 0)), # Base object không xác định
                    float(node_data.get('is_system_base', 0)),      # Base object hệ thống
                    float(node_data.get('is_user_base', 0)),        # Base object người dùng
                    
                    # Properties features (10)
                    float(node_data.get('has_tgid', 0)),            # Có tgid
                    float(node_data.get('tgid_norm', 0)),           # tgid chuẩn hóa
                    float(node_data.get('is_system_tgid', 0)),      # tgid hệ thống
                    float(node_data.get('is_user_tgid', 0)),        # tgid người dùng
                    float(node_data.get('has_prot', 0)),            # Có prot
                    float(node_data.get('is_prot_read', 0)),        # PROT_READ
                    float(node_data.get('is_prot_write', 0)),       # PROT_WRITE
                    float(node_data.get('is_prot_exec', 0)),        # PROT_EXEC
                    float(node_data.get('has_rc', 0)),              # Có rc
                    float(node_data.get('rc_norm', 0)),             # rc chuẩn hóa
                    
                    # OS features (1)
                    float(node_data.get('is_linux', 0)),            # Hệ điều hành Linux
                    
                    # Combined features (7)
                    float(node_data.get('is_large_readable', 0)),   # Vùng lớn + đọc
                    float(node_data.get('is_large_writable', 0)),   # Vùng lớn + ghi
                    float(node_data.get('is_large_executable', 0)), # Vùng lớn + thực thi
                    float(node_data.get('is_kernel_readable', 0)),  # Kernel + đọc
                    float(node_data.get('is_user_writable', 0)),    # User + ghi
                    float(node_data.get('is_first_base_readable', 0)), # Base 1 + đọc
                    float(node_data.get('is_second_base_writable', 0))  # Base 2 + ghi
                ]
            elif type_name == 'FLOW':
                # Flow features (44 features)
                features = [
                    # IP features (17)
                    float(node_data.get('is_local_ipv4', 0)),
                    float(node_data.get('is_local_ipv6', 0)),
                    float(node_data.get('is_local_private', 0)),
                    float(node_data.get('is_local_loopback', 0)),
                    float(node_data.get('is_local_multicast', 0)),
                    float(node_data.get('is_local_reserved', 0)),
                    float(node_data.get('is_local_unspecified', 0)),
                    float(node_data.get('local_ip_octet1', 0)),
                    float(node_data.get('local_ip_octet2', 0)),
                    float(node_data.get('is_remote_ipv4', 0)),
                    float(node_data.get('is_remote_ipv6', 0)),
                    float(node_data.get('is_remote_private', 0)),
                    float(node_data.get('is_remote_loopback', 0)),
                    float(node_data.get('is_remote_multicast', 0)),
                    float(node_data.get('is_remote_reserved', 0)),
                    float(node_data.get('is_remote_unspecified', 0)),
                    float(node_data.get('remote_ip_octet1', 0)),
                    
                    # Port features (12)
                    float(node_data.get('local_port_norm', 0)),
                    float(node_data.get('remote_port_norm', 0)),
                    float(node_data.get('is_local_well_known', 0)),
                    float(node_data.get('is_local_registered', 0)),
                    float(node_data.get('is_local_dynamic', 0)),
                    float(node_data.get('is_remote_well_known', 0)),
                    float(node_data.get('is_remote_registered', 0)),
                    float(node_data.get('is_remote_dynamic', 0)),
                    float(node_data.get('is_local_ephemeral', 0)),
                    float(node_data.get('is_remote_ephemeral', 0)),
                    float(node_data.get('is_local_privileged', 0)),
                    float(node_data.get('is_remote_privileged', 0)),
                    
                    # Protocol features (5)
                    float(node_data.get('is_tcp', 0)),
                    float(node_data.get('is_udp', 0)),
                    float(node_data.get('is_icmp', 0)),
                    float(node_data.get('is_igmp', 0)),
                    float(node_data.get('is_unknown_protocol', 0)),
                    
                    # New features (10)
                    # 1. Flow behavior features
                    float(node_data.get('is_long_flow', 0)),           # Flow kéo dài
                    float(node_data.get('is_short_flow', 0)),          # Flow ngắn
                    float(node_data.get('is_frequent_flow', 0)),       # Flow thường xuyên
                    
                    # 2. Flow security features
                    float(node_data.get('is_encrypted_flow', 0)),      # Flow được mã hóa
                    float(node_data.get('is_suspicious_flow', 0)),     # Flow đáng ngờ
                    
                    # 3. Flow protocol features
                    float(node_data.get('is_http_flow', 0)),           # Flow HTTP
                    float(node_data.get('is_https_flow', 0)),          # Flow HTTPS
                    
                    # 4. Flow direction features
                    float(node_data.get('is_outbound_flow', 0)),       # Flow đi ra
                    float(node_data.get('is_inbound_flow', 0)),        # Flow đi vào
                    float(node_data.get('is_internal_flow', 0))        # Flow nội bộ
                ]
            else:
                # Default features cho unknown types (44 zeros)
                features = [0.0] * 44
            
            nodes_by_type[type_id].append(node_id)
            node_features_by_type[type_id].append(features)
        
        # Convert to tensors
        feature_tensors = {}
        for type_id, features_list in node_features_by_type.items():
            if features_list:
                feature_matrix = torch.tensor(features_list, dtype=torch.float32)
                feature_tensors[type_id] = feature_matrix
                print(f"Node type {type_id}: {feature_matrix.shape[0]} nodes, "
                      f"{feature_matrix.shape[1]} features")
        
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

    def _extract_process_features(self, node_list: List) -> np.ndarray:
        """Trích xuất 44 features cho PROCESS nodes"""
        features = []
        for node in node_list:
            # 1. cid features (8)
            cid_features = [
                float(node.get('cid_norm', 0)),
                float(node.get('cid_category', 0)),
                float(node.get('is_low_pid', 0)),
                float(node.get('is_high_pid', 0)),
                float(node.get('is_system_pid', 0)),
                float(node.get('is_user_pid', 0)),
                float(node.get('is_privileged_pid', 0)),
                float(node.get('is_normal_pid', 0))
            ]
            
            # 2. parentSubject features (8)
            parent_features = [
                float(node.get('has_parent', 0)),
                float(node.get('parent_hash', 0)),
                float(node.get('parent_hash_category', 0)),
                float(node.get('is_system_parent', 0)),
                float(node.get('is_user_parent', 0)),
                float(node.get('is_privileged_parent', 0)),
                float(node.get('is_normal_parent', 0)),
                float(node.get('is_unknown_parent', 0))
            ]
            
            # 3. localPrincipal features (8)
            principal_features = [
                float(node.get('has_principal', 0)),
                float(node.get('principal_hash', 0)),
                float(node.get('principal_hash_category', 0)),
                float(node.get('is_system_principal', 0)),
                float(node.get('is_user_principal', 0)),
                float(node.get('is_privileged_principal', 0)),
                float(node.get('is_normal_principal', 0)),
                float(node.get('is_unknown_principal', 0))
            ]
            
            # 4. cmdLine features (14)
            cmd_features = [
                float(node.get('has_cmd', 0)),
                float(node.get('cmd_length', 0)),
                float(node.get('num_args', 0)),
                float(node.get('has_path_separator', 0)),
                float(node.get('has_absolute_path', 0)),
                float(node.get('is_windows_cmd', 0)),
                float(node.get('is_linux_cmd', 0)),
                float(node.get('is_system32', 0)),
                float(node.get('is_program_files', 0)),
                float(node.get('is_windows_dir', 0)),
                float(node.get('is_appdata', 0)),
                float(node.get('has_quotes', 0)),
                float(node.get('has_dash_flag', 0)),
                float(node.get('has_slash_flag', 0))
            ]
            
            # 5. os features (2)
            os_features = [
                float(node.get('is_linux', 0)),
                float(node.get('is_windows', 0))
            ]
            
            # 6. combined features (4)
            combined_features = [
                float(node.get('is_linux_with_linux_cmd', 0)),
                float(node.get('is_windows_with_windows_cmd', 0)),
                float(node.get('has_parent_and_principal', 0)),
                float(node.get('is_system_pid_linux', 0))
            ]
            
            # Combine all features
            node_features = (cid_features + parent_features + principal_features + 
                           cmd_features + os_features + combined_features)
            features.append(node_features)
            
        return np.array(features)

    def _extract_memory_features(self, node_list: List) -> np.ndarray:
        """Trích xuất 44 features cho MEMORY nodes"""
        features = []
        for node in node_list:
            # 1. memory_address features (10)
            addr_features = [
                float(node.get('memory_address_norm', 0)),
                float(node.get('is_page_aligned', 0)),
                float(node.get('is_2mb_aligned', 0)),
                float(node.get('is_1gb_aligned', 0)),
                float(node.get('is_kernel_space', 0)),
                float(node.get('is_user_space', 0)),
                float(node.get('is_low_memory', 0)),
                float(node.get('is_high_memory', 0)),
                float(node.get('has_high_bits_set', 0)),
                float(node.get('has_low_bits_set', 0))
            ]
            
            # 2. size features (8)
            size_features = [
                float(node.get('size_norm', 0)),
                float(node.get('size_category', 0)),
                float(node.get('is_page_size', 0)),
                float(node.get('is_huge_page', 0)),
                float(node.get('is_large_page', 0)),
                float(node.get('is_tiny_allocation', 0)),
                float(node.get('is_massive_allocation', 0)),
                float(node.get('size_to_page_ratio', 0))
            ]
            
            # 3. base_object features (8)
            base_features = [
                float(node.get('base_object_0', 0)),
                float(node.get('base_object_1', 0)),
                float(node.get('has_base_object', 0)),
                float(node.get('is_first_base_object', 0)),
                float(node.get('is_second_base_object', 0)),
                float(node.get('is_unknown_base_object', 0)),
                float(node.get('is_system_base', 0)),
                float(node.get('is_user_base', 0))
            ]
            
            # 4. tgid features (6)
            tgid_features = [
                float(node.get('has_tgid', 0)),
                float(node.get('tgid_norm', 0)),
                float(node.get('is_system_tgid', 0)),
                float(node.get('is_user_tgid', 0)),
                float(node.get('is_privileged_tgid', 0)),
                float(node.get('is_normal_tgid', 0))
            ]
            
            # 5. properties features (6)
            prop_features = [
                float(node.get('has_prot', 0)),
                float(node.get('is_prot_read', 0)),
                float(node.get('is_prot_write', 0)),
                float(node.get('is_prot_exec', 0)),
                float(node.get('has_rc', 0)),
                float(node.get('rc_norm', 0)),
                float(node.get('is_success_rc', 0)),
                float(node.get('is_error_rc', 0))
            ]
            
            # 6. combined features (6)
            combined_features = [
                float(node.get('is_large_readable', 0)),
                float(node.get('is_large_writable', 0)),
                float(node.get('is_large_executable', 0)),
                float(node.get('is_kernel_readable', 0)),
                float(node.get('is_user_writable', 0)),
                float(node.get('is_first_base_readable', 0)),
                float(node.get('is_second_base_writable', 0)),
                float(node.get('is_kernel_large', 0)),
                float(node.get('is_user_large', 0)),
                float(node.get('is_system_mapped', 0)),
                float(node.get('is_user_executable', 0))
            ]
            
            # Combine all features
            node_features = (addr_features + size_features + base_features + 
                           tgid_features + prop_features + combined_features)
            features.append(node_features)
            
        return np.array(features)

    def extract_flow_features(self, attr_dict: dict) -> dict:
        """Trích xuất và chuẩn hóa features cho FLOW nodes
        
        Xử lý các đặc trưng:
        - localAddress: Phân tích và chuẩn hóa địa chỉ local (IP, domain, special)
        - localPort: Chuẩn hóa và phân loại port local
        - remoteAddress: Phân tích và chuẩn hóa địa chỉ remote (IPv4, IPv6, domain)
        - remotePort: Chuẩn hóa và phân loại port remote
        - ipProtocol: Chuẩn hóa và phân loại giao thức mạng
        """
        features = {}
        
        # 1. Xử lý localAddress (9 features)
        local_addr = attr_dict.get('localAddress', '')
        
        # Mapping các giá trị độc nhất của localAddress
        local_addr_values = {
            '10.0.6.60': 0,    # private IP
            'NA': 1,           # not available
            '127.0.0.1': 2,    # loopback
            '/com/ubuntu/upstart': 3,  # domain path
            'LOCAL': 4,        # special
            '/tmp/.X11-unix/X0': 5,   # unix socket
            '0.0.0.0': 6,      # unspecified
            'NETLINK': 7,      # special
            '128.55.12.110': 8 # public IP
        }
        
        # One-hot encoding cho localAddress
        for addr_val, idx in local_addr_values.items():
            features[f'local_addr_{idx}'] = 1 if local_addr == addr_val else 0
        
        # 2. Xử lý localPort (8 features)
        try:
            local_port = float(attr_dict.get('localPort', 0))
            # Chuẩn hóa về [0,1] trong miền [0,65535]
            features['local_port_norm'] = local_port / 65535.0
            
            # Phân loại ports
            well_known_ports = {20, 21, 22, 23, 25, 53, 80, 110, 143, 443, 993, 995}
            registered_ports = set(range(1024, 49152))
            dynamic_ports = set(range(49152, 65536))
            
            features['is_local_well_known'] = 1 if local_port in well_known_ports else 0
            features['is_local_registered'] = 1 if local_port in registered_ports else 0
            features['is_local_dynamic'] = 1 if local_port in dynamic_ports else 0
            features['is_local_privileged'] = 1 if local_port < 1024 else 0
            
            # Thêm phân loại port theo ứng dụng
            features['is_local_http'] = 1 if local_port in {80, 8080} else 0
            features['is_local_https'] = 1 if local_port in {443, 8443} else 0
            features['is_local_dns'] = 1 if local_port == 53 else 0
        except:
            for key in ['local_port_norm', 'is_local_well_known', 'is_local_registered',
                       'is_local_dynamic', 'is_local_privileged', 'is_local_http',
                       'is_local_https', 'is_local_dns']:
                features[key] = 0
        
        # 3. Xử lý remoteAddress (8 features)
        remote_addr = attr_dict.get('remoteAddress', '')
        
        # Phân tích loại địa chỉ remote
        features['is_remote_ipv4'] = 1 if re.match(r'^\d+\.\d+\.\d+\.\d+$', remote_addr) else 0
        features['is_remote_ipv6'] = 1 if ':' in remote_addr else 0
        features['is_remote_domain'] = 1 if not features['is_remote_ipv4'] and not features['is_remote_ipv6'] else 0
        
        # Phân tích địa chỉ IP nếu là IPv4
        if features['is_remote_ipv4']:
            try:
                ip = ipaddress.ip_address(remote_addr)
                features['is_remote_private'] = 1 if ip.is_private else 0
                features['is_remote_loopback'] = 1 if ip.is_loopback else 0
                features['is_remote_multicast'] = 1 if ip.is_multicast else 0
                features['remote_ip_octet1'] = int(str(ip).split('.')[0]) / 255.0  # Chuẩn hóa octet đầu
            except:
                for key in ['is_remote_private', 'is_remote_loopback', 'is_remote_multicast',
                           'remote_ip_octet1']:
                    features[key] = 0
        else:
            for key in ['is_remote_private', 'is_remote_loopback', 'is_remote_multicast',
                       'remote_ip_octet1']:
                features[key] = 0
        
        # 4. Xử lý remotePort (8 features)
        try:
            remote_port = float(attr_dict.get('remotePort', 0))
            # Chuẩn hóa về [0,1] trong miền [0,65535]
            features['remote_port_norm'] = remote_port / 65535.0
            
            # Phân loại ports
            well_known_ports = {20, 21, 22, 23, 25, 53, 80, 110, 143, 443, 993, 995}
            registered_ports = set(range(1024, 49152))
            dynamic_ports = set(range(49152, 65536))
            
            features['is_remote_well_known'] = 1 if remote_port in well_known_ports else 0
            features['is_remote_registered'] = 1 if remote_port in registered_ports else 0
            features['is_remote_dynamic'] = 1 if remote_port in dynamic_ports else 0
            features['is_remote_privileged'] = 1 if remote_port < 1024 else 0
            
            # Thêm phân loại port theo ứng dụng
            features['is_remote_http'] = 1 if remote_port in {80, 8080} else 0
            features['is_remote_https'] = 1 if remote_port in {443, 8443} else 0
            features['is_remote_dns'] = 1 if remote_port == 53 else 0
        except:
            for key in ['remote_port_norm', 'is_remote_well_known', 'is_remote_registered',
                       'is_remote_dynamic', 'is_remote_privileged', 'is_remote_http',
                       'is_remote_https', 'is_remote_dns']:
                features[key] = 0
        
        # 5. Xử lý ipProtocol (11 features)
        try:
            protocol = float(attr_dict.get('ipProtocol', 0))
            # Chuẩn hóa về [0,1] trong miền [0,58]
            features['protocol_norm'] = protocol / 58.0
            
            # One-hot encoding cho các giao thức phổ biến
            common_protocols = {
                1: 'ICMP',
                6: 'TCP',
                17: 'UDP',
                58: 'ICMPv6'
            }
            for proto_num, proto_name in common_protocols.items():
                features[f'is_{proto_name.lower()}'] = 1 if protocol == proto_num else 0
            
            # Phân loại giao thức
            features['is_control_protocol'] = 1 if protocol in {1, 58} else 0  # ICMP, ICMPv6
            features['is_transport_protocol'] = 1 if protocol in {6, 17} else 0  # TCP, UDP
            features['is_unknown_protocol'] = 1 if protocol not in common_protocols else 0
            features['is_common_protocol'] = 1 if protocol in {1, 6, 17, 58} else 0
        except:
            for key in ['protocol_norm', 'is_icmp', 'is_tcp', 'is_udp', 'is_icmpv6',
                       'is_control_protocol', 'is_transport_protocol', 'is_unknown_protocol',
                       'is_common_protocol']:
                features[key] = 0
        
        # 6. Thêm các features kết hợp (10 features)
        # Kết hợp protocol và port
        features['is_http_flow'] = 1 if (features.get('is_tcp', 0) and 
                                       (features.get('local_port_norm', 0) == 80/65535 or 
                                        features.get('remote_port_norm', 0) == 80/65535)) else 0
        features['is_https_flow'] = 1 if (features.get('is_tcp', 0) and 
                                        (features.get('local_port_norm', 0) == 443/65535 or 
                                         features.get('remote_port_norm', 0) == 443/65535)) else 0
        features['is_dns_flow'] = 1 if (features.get('is_udp', 0) and 
                                      (features.get('local_port_norm', 0) == 53/65535 or 
                                       features.get('remote_port_norm', 0) == 53/65535)) else 0
        
        # Kết hợp local address và port
        features['is_local_loopback_privileged'] = 1 if (features.get('local_addr_2', 0) and 
                                                       features.get('is_local_privileged', 0)) else 0
        features['is_local_private_privileged'] = 1 if (features.get('local_addr_0', 0) and 
                                                      features.get('is_local_privileged', 0)) else 0
        
        # Kết hợp remote address và port
        features['is_remote_private_privileged'] = 1 if (features.get('is_remote_private', 0) and 
                                                       features.get('is_remote_privileged', 0)) else 0
        features['is_remote_public_well_known'] = 1 if (not features.get('is_remote_private', 0) and 
                                                      features.get('is_remote_well_known', 0)) else 0
        
        # Kết hợp protocol và address
        features['is_tcp_private'] = 1 if (features.get('is_tcp', 0) and 
                                         (features.get('is_local_private', 0) or 
                                          features.get('is_remote_private', 0))) else 0
        features['is_udp_public'] = 1 if (features.get('is_udp', 0) and 
                                        (not features.get('is_local_private', 0) or 
                                         not features.get('is_remote_private', 0))) else 0
        features['is_icmp_local'] = 1 if (features.get('is_icmp', 0) and 
                                        (features.get('local_addr_2', 0) or 
                                         features.get('is_remote_loopback', 0))) else 0
        
        return features

if __name__ == "__main__":
    # Test the feature engineering
    import sys
    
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
