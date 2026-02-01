import pickle
import re
import json
import ipaddress
from collections import Counter, defaultdict
import numpy as np
from typing import Dict, List, Tuple
import hashlib

# Mapping từ operation sang edge_type
OPERATION_MAP = {
    'accept': 0, 'bind': 1, 'change_principal': 2, 'close': 3, 'connect': 4,
    'create': 5, 'delete': 6, 'execute': 7, 'exit': 8, 'fork': 9,
    'link': 10, 'load': 11, 'map': 12, 'modify': 13, 'open': 14,
    'other': 15, 'protect': 16, 'read': 17, 'read_socket_params': 18, 'receive': 19,
    'rename': 20, 'send': 21, 'shm': 22, 'update': 23, 'write': 24,
    'write_socket_params': 25
}

# Mapping từ node_type sang type_id
NODE_TYPE_MAP = {
    'FILE': 0,
    'PROCESS': 1, 
    'MEMORY': 2,
    'FLOW': 3
}

def normalize_timestamps(edges: List[dict]) -> List[dict]:
    """Normalize timestamps to range [0,1]"""
    timestamps = [edge['timestamp'] for edge in edges if 'timestamp' in edge]
    
    if not timestamps:  # Nếu không có timestamp nào
        print("[!] Warning: Không tìm thấy timestamp nào trong edges")
        for edge in edges:
            edge['timestamp_normalized'] = 0.0
        return edges
        
    min_time = min(timestamps)
    max_time = max(timestamps)
    time_range = max_time - min_time
    
    for edge in edges:
        if 'timestamp' in edge:
            edge['timestamp_normalized'] = (edge['timestamp'] - min_time) / time_range if time_range != 0 else 0
        else:
            edge['timestamp_normalized'] = 0.0
    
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

def extract_flow_features(attr_dict: dict) -> dict:
    """Trích xuất và chuẩn hóa features cho FLOW nodes
    
    Xử lý các đặc trưng:
    - localAddress: Phân tích và chuẩn hóa địa chỉ local (IP, domain, special)
    - localPort: Chuẩn hóa và phân loại port local
    - remoteAddress: Phân tích và chuẩn hóa địa chỉ remote (IPv4, IPv6, domain)
    - remotePort: Chuẩn hóa và phân loại port remote
    - ipProtocol: Chuẩn hóa và phân loại giao thức mạng
    """
    features = {}
    
    # 1. Xử lý localAddress (8 features)
    local_addr = attr_dict.get('localAddress', '')
    
    # Mapping các giá trị đặc biệt của localAddress (chỉ giữ 5 giá trị quan trọng nhất)
    local_addr_values = {
        '127.0.0.1': 0,  # loopback
        '0.0.0.0': 1,    # unspecified
        '10.0.6.60': 2,  # private IP
        'LOCAL': 3,      # special
        'NETLINK': 4     # special
    }
    
    # One-hot encoding cho localAddress đặc biệt
    for addr_val, idx in local_addr_values.items():
        features[f'local_addr_{idx}'] = 1 if local_addr == addr_val else 0
    
    # Phân tích loại địa chỉ local
    features['is_local_ip'] = 1 if re.match(r'^\d+\.\d+\.\d+\.\d+$', local_addr) else 0
    features['is_local_domain'] = 1 if '/' in local_addr else 0
    features['is_local_special'] = 1 if local_addr in ['NA', 'LOCAL', 'NETLINK'] else 0
    
    # 2. Xử lý localPort (6 features)
    try:
        local_port = float(attr_dict.get('localPort', 0))
        features['local_port_norm'] = local_port / 65535.0
        
        # Phân loại ports
        well_known_ports = {20, 21, 22, 23, 25, 53, 80, 110, 143, 443, 993, 995}
        registered_ports = set(range(1024, 49152))
        dynamic_ports = set(range(49152, 65536))
        
        features['is_local_well_known'] = 1 if local_port in well_known_ports else 0
        features['is_local_registered'] = 1 if local_port in registered_ports else 0
        features['is_local_dynamic'] = 1 if local_port in dynamic_ports else 0
        features['is_local_privileged'] = 1 if local_port < 1024 else 0
    except:
        for key in ['local_port_norm', 'is_local_well_known', 'is_local_registered',
                   'is_local_dynamic', 'is_local_privileged']:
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
            features['remote_ip_octet1'] = int(str(ip).split('.')[0])
        except:
            for key in ['is_remote_private', 'is_remote_loopback', 'is_remote_multicast',
                       'remote_ip_octet1']:
                features[key] = 0
    else:
        for key in ['is_remote_private', 'is_remote_loopback', 'is_remote_multicast',
                   'remote_ip_octet1']:
            features[key] = 0
    
    # 4. Xử lý remotePort (6 features)
    try:
        remote_port = float(attr_dict.get('remotePort', 0))
        features['remote_port_norm'] = remote_port / 65535.0
        
        # Phân loại ports
        well_known_ports = {20, 21, 22, 23, 25, 53, 80, 110, 143, 443, 993, 995}
        registered_ports = set(range(1024, 49152))
        dynamic_ports = set(range(49152, 65536))
        
        features['is_remote_well_known'] = 1 if remote_port in well_known_ports else 0
        features['is_remote_registered'] = 1 if remote_port in registered_ports else 0
        features['is_remote_dynamic'] = 1 if remote_port in dynamic_ports else 0
        features['is_remote_privileged'] = 1 if remote_port < 1024 else 0
    except:
        for key in ['remote_port_norm', 'is_remote_well_known', 'is_remote_registered',
                   'is_remote_dynamic', 'is_remote_privileged']:
            features[key] = 0
    
    # 5. Xử lý ipProtocol (8 features)
    try:
        protocol = float(attr_dict.get('ipProtocol', 0))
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
    except:
        for key in ['protocol_norm', 'is_icmp', 'is_tcp', 'is_udp', 'is_icmpv6',
                   'is_control_protocol', 'is_transport_protocol', 'is_unknown_protocol']:
            features[key] = 0
    
    # 6. Thêm các features kết hợp (8 features)
    # Kết hợp protocol và port
    features['is_http'] = 1 if (features.get('is_tcp', 0) and features.get('remote_port_norm', 0) == 80/65535) else 0
    features['is_https'] = 1 if (features.get('is_tcp', 0) and features.get('remote_port_norm', 0) == 443/65535) else 0
    features['is_ssh'] = 1 if (features.get('is_tcp', 0) and features.get('remote_port_norm', 0) == 22/65535) else 0
    features['is_dns'] = 1 if (features.get('is_udp', 0) and features.get('remote_port_norm', 0) == 53/65535) else 0
    
    # Kết hợp local address và port
    features['is_local_loopback_privileged'] = 1 if (features['is_local_ip'] and features['is_local_privileged']) else 0
    
    # Kết hợp remote address và port
    features['is_remote_private_privileged'] = 1 if (features['is_remote_private'] and features['is_remote_privileged']) else 0
    features['is_remote_public_well_known'] = 1 if (not features['is_remote_private'] and features['is_remote_well_known']) else 0
    
    return features

def extract_memory_features(attr_dict: dict) -> dict:
    """Trích xuất và chuẩn hóa features cho MEMORY nodes
    
    Xử lý các đặc trưng:
    - memory_address: Chuẩn hóa và phân tích địa chỉ
    - size: Chuẩn hóa và phân loại kích thước
    - base_object: Hash của base object
    - tgid: Chuẩn hóa và phân nhóm
    - properties: Phân tích thuộc tính bộ nhớ
    """
    features = {}
    
    # 1. Xử lý memory_address (10 features)
    try:
        memory_address = int(attr_dict.get('memory_address', 0))
        # Chuẩn hóa về [0,1] trong miền giá trị [4317184, 140720100007936]
        min_addr = 4317184.0
        max_addr = 140720100007936.0
        features['memory_address_norm'] = (memory_address - min_addr) / (max_addr - min_addr)
        
        # Phân tích địa chỉ
        # Kiểm tra alignment
        features['is_page_aligned'] = 1 if memory_address % 4096 == 0 else 0
        features['is_2mb_aligned'] = 1 if memory_address % (2 * 1024 * 1024) == 0 else 0
        features['is_1gb_aligned'] = 1 if memory_address % (1024 * 1024 * 1024) == 0 else 0
        
        # Phân vùng bộ nhớ
        features['is_kernel_space'] = 1 if memory_address > 0xffff800000000000 else 0
        features['is_user_space'] = 1 if memory_address < 0x0000800000000000 else 0
        features['is_low_memory'] = 1 if memory_address < 0x100000000 else 0
        features['is_high_memory'] = 1 if memory_address > 0xffff000000000000 else 0
        
        # Phân tích bit pattern
        features['has_high_bits_set'] = 1 if memory_address & 0xFFFF000000000000 else 0
        features['has_low_bits_set'] = 1 if memory_address & 0x000000000000FFFF else 0
    except:
        for key in ['memory_address_norm', 'is_page_aligned', 'is_2mb_aligned', 'is_1gb_aligned',
                   'is_kernel_space', 'is_user_space', 'is_low_memory', 'is_high_memory',
                   'has_high_bits_set', 'has_low_bits_set']:
            features[key] = 0
    
    # 2. Xử lý size (8 features)
    try:
        size = int(attr_dict.get('size', 0))
        # Chuẩn hóa về [0,1] trong miền giá trị [1, 1073741824]
        min_size = 1.0
        max_size = 1073741824.0
        features['size_norm'] = (size - min_size) / (max_size - min_size)
        
        # Phân loại kích thước
        features['size_category'] = 0  # default
        if size <= 4096:  # 4KB
            features['size_category'] = 1  # small
        elif size <= 1048576:  # 1MB
            features['size_category'] = 2  # medium
        elif size <= 104857600:  # 100MB
            features['size_category'] = 3  # large
        else:
            features['size_category'] = 4  # very large
        
        # Đặc điểm kích thước
        features['is_page_size'] = 1 if size == 4096 else 0
        features['is_huge_page'] = 1 if size >= 2097152 else 0  # 2MB
        features['is_large_page'] = 1 if size >= 1048576 else 0  # 1MB
        features['is_tiny_allocation'] = 1 if size <= 64 else 0
        features['is_massive_allocation'] = 1 if size >= 536870912 else 0  # 512MB
    except:
        for key in ['size_norm', 'size_category', 'is_page_size', 'is_huge_page',
                   'is_large_page', 'is_tiny_allocation', 'is_massive_allocation']:
            features[key] = 0
    
    # 3. Xử lý base_object (8 features)
    base_object = attr_dict.get('base_object', '')
    if base_object:
        # Tạo hash của base_object để giảm kích thước feature
        features['base_object_hash'] = int(hashlib.md5(base_object.encode()).hexdigest()[:8], 16) % 1000
        features['has_base_object'] = 1
        # Thêm các đặc điểm của base object
        features['base_object_category'] = features['base_object_hash'] // 200  # Chia thành 5 nhóm
        features['is_system_base'] = 1 if features['base_object_hash'] < 200 else 0
        features['is_user_base'] = 1 if features['base_object_hash'] >= 200 else 0
        features['is_privileged_base'] = 1 if features['base_object_hash'] < 100 else 0
        features['is_normal_base'] = 1 if 100 <= features['base_object_hash'] < 500 else 0
        features['is_unknown_base'] = 1 if features['base_object_hash'] >= 500 else 0
    else:
        for key in ['base_object_hash', 'has_base_object', 'base_object_category',
                   'is_system_base', 'is_user_base', 'is_privileged_base',
                   'is_normal_base', 'is_unknown_base']:
            features[key] = 0
    
    # 4. Xử lý tgid (6 features)
    try:
        tgid = int(attr_dict.get('tgid', 0))
        # Chuẩn hóa về [0,1] trong miền giá trị [3247, 28500]
        min_tgid = 3247.0
        max_tgid = 28500.0
        features['tgid_norm'] = (tgid - min_tgid) / (max_tgid - min_tgid)
        
        # Phân nhóm tgid
        features['tgid_category'] = 0  # default
        if tgid <= 5000:
            features['tgid_category'] = 1  # low
        elif tgid <= 10000:
            features['tgid_category'] = 2  # medium
        elif tgid <= 20000:
            features['tgid_category'] = 3  # high
        else:
            features['tgid_category'] = 4  # very high
        
        # Đặc điểm tgid
        features['is_system_tgid'] = 1 if tgid < 1000 else 0
        features['is_user_tgid'] = 1 if tgid > 1000 else 0
    except:
        for key in ['tgid_norm', 'tgid_category', 'is_system_tgid', 'is_user_tgid']:
            features[key] = 0
    
    # 5. Xử lý properties (6 features)
    properties = attr_dict.get('properties', '')
    # Phân tích thuộc tính
    features['is_mapped'] = 1 if properties == 'map' else 0
    features['is_shared'] = 1 if 'shared' in properties.lower() else 0
    features['is_private'] = 1 if 'private' in properties.lower() else 0
    features['is_executable'] = 1 if 'exec' in properties.lower() else 0
    features['is_writable'] = 1 if 'write' in properties.lower() else 0
    features['is_readable'] = 1 if 'read' in properties.lower() else 0
    
    # 6. Thêm các features kết hợp (6 features)
    # Kết hợp size và properties
    features['is_mapped_large'] = 1 if (features['is_mapped'] and features['size_category'] >= 3) else 0
    features['is_mapped_huge'] = 1 if (features['is_mapped'] and features['is_huge_page']) else 0
    
    # Kết hợp memory address và size
    features['is_kernel_large'] = 1 if (features['is_kernel_space'] and features['size_category'] >= 3) else 0
    features['is_user_large'] = 1 if (features['is_user_space'] and features['size_category'] >= 3) else 0
    
    # Kết hợp tgid và properties
    features['is_system_mapped'] = 1 if (features['is_system_tgid'] and features['is_mapped']) else 0
    features['is_user_executable'] = 1 if (features['is_user_tgid'] and features['is_executable']) else 0
    
    return features

def extract_process_features(attr_dict: dict) -> dict:
    """Trích xuất và chuẩn hóa features cho PROCESS nodes
    
    Xử lý các đặc trưng:
    - cid: Chuẩn hóa về [0,1] trong miền [0,32767]
    - parentSubject: UUID của process cha
    - localPrincipal: UUID của quyền thực thi
    - cmdLine: Phân tích lệnh thực thi
    - os: One-hot encoding cho 2 hệ điều hành
    """
    features = {}
    
    # 1. Xử lý cid (8 features)
    try:
        cid = float(attr_dict.get('cid', 0))
        # Chuẩn hóa về [0,1] trong miền [0,32767]
        features['cid_norm'] = cid / 32767.0
        
        # Phân nhóm cid
        features['cid_category'] = 0  # default
        if cid <= 8191:  # 25%
            features['cid_category'] = 1  # low
        elif cid <= 16383:  # 50%
            features['cid_category'] = 2  # medium
        elif cid <= 24575:  # 75%
            features['cid_category'] = 3  # high
        else:
            features['cid_category'] = 4  # very high
            
        # Thêm binary features cho các cid đặc biệt
        features['is_low_pid'] = 1 if cid < 1000 else 0  # System processes thường có PID thấp
        features['is_high_pid'] = 1 if cid > 24575 else 0  # User processes thường có PID cao
        features['is_system_pid'] = 1 if cid < 1000 else 0  # System processes
        features['is_user_pid'] = 1 if cid > 1000 else 0  # User processes
    except:
        for key in ['cid_norm', 'cid_category', 'is_low_pid', 'is_high_pid',
                   'is_system_pid', 'is_user_pid']:
            features[key] = 0
    
    # 2. Xử lý parentSubject (8 features)
    parent_subject = attr_dict.get('parentSubject', '')
    features['has_parent'] = 1 if parent_subject else 0
    
    # Tạo hash của parentSubject để giảm kích thước feature
    if parent_subject:
        features['parent_hash'] = int(hashlib.md5(parent_subject.encode()).hexdigest()[:8], 16) % 1000
        # Thêm các đặc điểm của parent
        features['parent_hash_category'] = features['parent_hash'] // 200  # Chia thành 5 nhóm
        features['is_system_parent'] = 1 if features['parent_hash'] < 200 else 0
        features['is_user_parent'] = 1 if features['parent_hash'] >= 200 else 0
        features['is_privileged_parent'] = 1 if features['parent_hash'] < 100 else 0
        features['is_normal_parent'] = 1 if 100 <= features['parent_hash'] < 500 else 0
        features['is_unknown_parent'] = 1 if features['parent_hash'] >= 500 else 0
    else:
        for key in ['parent_hash', 'parent_hash_category', 'is_system_parent',
                   'is_user_parent', 'is_privileged_parent', 'is_normal_parent',
                   'is_unknown_parent']:
            features[key] = 0
    
    # 3. Xử lý localPrincipal (8 features)
    local_principal = attr_dict.get('localPrincipal', '')
    features['has_principal'] = 1 if local_principal else 0
    
    # Tạo hash của localPrincipal
    if local_principal:
        features['principal_hash'] = int(hashlib.md5(local_principal.encode()).hexdigest()[:8], 16) % 1000
        # Thêm các đặc điểm của principal
        features['principal_hash_category'] = features['principal_hash'] // 200  # Chia thành 5 nhóm
        features['is_system_principal'] = 1 if features['principal_hash'] < 200 else 0
        features['is_user_principal'] = 1 if features['principal_hash'] >= 200 else 0
        features['is_privileged_principal'] = 1 if features['principal_hash'] < 100 else 0
        features['is_normal_principal'] = 1 if 100 <= features['principal_hash'] < 500 else 0
        features['is_unknown_principal'] = 1 if features['principal_hash'] >= 500 else 0
    else:
        for key in ['principal_hash', 'principal_hash_category', 'is_system_principal',
                   'is_user_principal', 'is_privileged_principal', 'is_normal_principal',
                   'is_unknown_principal']:
            features[key] = 0
    
    # 4. Xử lý cmdLine (14 features)
    cmd_line = attr_dict.get('cmdLine', '')
    features['has_cmd'] = 1 if cmd_line and cmd_line != 'null' else 0
    
    if cmd_line and cmd_line != 'null':
        # Phân tích lệnh thực thi
        cmd_parts = cmd_line.split()
        cmd = cmd_parts[0] if cmd_parts else ''
        args = cmd_parts[1:] if len(cmd_parts) > 1 else []
        
        # Đặc điểm của lệnh
        features['cmd_length'] = len(cmd_line)
        features['num_args'] = len(args)
        features['has_path_separator'] = 1 if ('/' in cmd_line or '\\' in cmd_line) else 0
        features['has_absolute_path'] = 1 if (cmd_line.startswith('/') or cmd_line.startswith('"C:\\')) else 0
        
        # Phân loại lệnh theo OS
        is_windows = '\\' in cmd_line or cmd_line.startswith('"C:\\')
        features['is_windows_cmd'] = 1 if is_windows else 0
        features['is_linux_cmd'] = 1 if not is_windows else 0
        
        # Phân tích đường dẫn
        if is_windows:
            # Windows paths
            features['is_system32'] = 1 if 'system32' in cmd_line.lower() else 0
            features['is_program_files'] = 1 if 'program files' in cmd_line.lower() else 0
            features['is_windows_dir'] = 1 if 'windows' in cmd_line.lower() else 0
            features['is_appdata'] = 1 if 'appdata' in cmd_line.lower() else 0
        else:
            # Linux paths
            features['is_bin'] = 1 if '/bin/' in cmd_line else 0
            features['is_usr'] = 1 if '/usr/' in cmd_line else 0
            features['is_etc'] = 1 if '/etc/' in cmd_line else 0
            features['is_var'] = 1 if '/var/' in cmd_line else 0
            features['is_lib'] = 1 if '/lib/' in cmd_line else 0
        
        # Phân tích arguments
        features['has_quotes'] = 1 if '"' in cmd_line else 0
        features['has_dash_flag'] = 1 if any(arg.startswith('-') for arg in args) else 0
        features['has_slash_flag'] = 1 if any(arg.startswith('/') for arg in args) else 0
        features['has_equals'] = 1 if '=' in cmd_line else 0
        
        # Phân tích đường dẫn trong arguments
        path_args = [arg for arg in args if '/' in arg or '\\' in arg]
        features['num_path_args'] = len(path_args)
        
    else:
        # Set default values khi không có cmdLine
        for key in ['cmd_length', 'num_args', 'has_path_separator', 'has_absolute_path',
                   'is_windows_cmd', 'is_linux_cmd', 'is_system32', 'is_program_files',
                   'is_windows_dir', 'is_appdata', 'is_bin', 'is_usr', 'is_etc',
                   'is_var', 'is_lib', 'has_quotes', 'has_dash_flag', 'has_slash_flag',
                   'has_equals', 'num_path_args']:
            features[key] = 0
    
    # 5. Xử lý os (2 features)
    os_type = attr_dict.get('os', '')
    # One-hot encoding cho os
    features['is_linux'] = 1 if os_type == 'LINUX' else 0
    features['is_windows'] = 1 if os_type == 'WINDOWS' else 0
    
    # 6. Thêm các features kết hợp (4 features)
    # Kết hợp os và cmd type
    features['is_linux_with_linux_cmd'] = 1 if (features['is_linux'] and features['is_linux_cmd']) else 0
    features['is_windows_with_windows_cmd'] = 1 if (features['is_windows'] and features['is_windows_cmd']) else 0
    
    # Kết hợp parent và principal
    features['has_parent_and_principal'] = 1 if (features['has_parent'] and features['has_principal']) else 0
    
    # Kết hợp cid và os
    features['is_system_pid_linux'] = 1 if (features['is_system_pid'] and features['is_linux']) else 0
    
    return features

def extract_file_features(attr_dict: dict) -> dict:
    """Trích xuất và chuẩn hóa features cho FILE nodes
    
    Xử lý các đặc trưng:
    - hostID: One-hot encoding cho 3 giá trị độc nhất
    - type: One-hot encoding cho 7 loại file object
    - path: Chuẩn hóa và trích xuất đặc điểm từ đường dẫn
    - permission: Phân tích quyền truy cập từ hex với 18 giá trị độc nhất
    - os: One-hot encoding cho 2 hệ điều hành
    """
    features = {}
    
    # 1. Xử lý hostID
    host_id = attr_dict.get('hostID', '')
    host_id_values = {
        'D2842312-8456-4C8E-ADD6-E2295D0939D3': 0,
        '0A00063C-5254-00F0-0D60-000000000070': 1,
        'E621F964-5A66-0F89-30E0-67ADB2A5EC28': 2
    }
    # One-hot encoding cho hostID
    for host_val, idx in host_id_values.items():
        features[f'host_id_{idx}'] = 1 if host_id == host_val else 0
    
    # 2. Xử lý type
    file_type = attr_dict.get('type', '')
    file_types = {
        'FILE_OBJECT_PEFILE': 0,
        'FILE_OBJECT_CHAR': 1,
        'FILE_OBJECT_BLOCK': 2,
        'FILE_OBJECT_UNIX_SOCKET': 3,
        'FILE_OBJECT_FILE': 4,
        'FILE_OBJECT_DIR': 5,
        'FILE_OBJECT_LINK': 6
    }
    # One-hot encoding cho file type
    for type_val, idx in file_types.items():
        features[f'type_{idx}'] = 1 if file_type == type_val else 0
    
    # 3. Xử lý path
    path = attr_dict.get('path', '')
    features['path'] = path if path else ''
    
    # Chuẩn hóa path
    path = path.lower().replace('\\', '/') if path else ''
    
    # Phân tích đường dẫn
    path_parts = path.split('/') if path else []
    features['path_depth'] = len([p for p in path_parts if p])
    features['has_extension'] = 1 if path and '.' in path_parts[-1] else 0
    
    # Phân loại đường dẫn
    system_paths = {'/bin/', '/usr/', '/lib/', '/etc/', '/var/', '/dev/', '/proc/', '/sys/'}
    features['is_system_path'] = 1 if any(sys_path in path for sys_path in system_paths) else 0
    features['is_tmp_path'] = 1 if '/tmp/' in path else 0
    features['is_home_path'] = 1 if '/home/' in path else 0
    features['is_config_path'] = 1 if any(x in path for x in ['.config', 'conf', 'cfg', 'ini']) else 0
    features['is_log_path'] = 1 if any(x in path for x in ['.log', 'log/', 'logs/']) else 0
    
    # 4. Xử lý permission
    perm_value = attr_dict.get('permission')
    if perm_value is None or perm_value == 'null':
        perm_hex = '0'
    else:
        # Chuyển đổi giá trị số thành hex string nếu cần
        if isinstance(perm_value, (int, float)):
            perm_hex = f"{int(perm_value):04X}"  # Chuyển số thành hex string 4 ký tự
        else:
            perm_hex = str(perm_value)  # Giữ nguyên nếu là string
    
    # Mapping các giá trị permission độc nhất
    perm_values = {
        '01FF': 0,  # rwxrwxrwx (0o777)
        '01B0': 1,  # rw-rw---- (0o660)
        '01FD': 2,  # rwxrwxr-x (0o775)
        '05FD': 3,  # rwxrwxr-x (0o2775) [setgid]
        '03FF': 4,  # rwxrwxrwx (0o1777) [sticky]
        '01ED': 5,  # rwxr-xr-x (0o755)
        '09ED': 6,  # rwxr-xr-x (0o4755) [setuid]
        '09EC': 7,  # rwxr-xr-- (0o4754) [setuid]
        '01A0': 8,  # rw-r----- (0o640)
        '07FF': 9,  # rwxrwxrwx (0o3777) [setgid, sticky]
        '01F8': 10, # rwxrwx--- (0o770)
        '01C0': 11, # rwx------ (0o700)
        '01A4': 12, # rw-r--r-- (0o644)
        '01B6': 13, # rw-rw-rw- (0o666)
        '016D': 14, # r-xr-xr-x (0o555)
        '01B4': 15, # rw-rw-r-- (0o664)
        '05ED': 16, # rwxr-xr-x (0o2755) [setgid]
        '07FD': 17, # rwxrwxr-x (0o3775) [setgid, sticky]
        '0180': 18  # rw------- (0o600)
    }
    
    # One-hot encoding cho permission
    for perm_val, idx in perm_values.items():
        features[f'perm_{idx}'] = 1 if perm_hex == perm_val else 0
    
    # Phân tích quyền truy cập
    try:
        # Chuyển đổi hex string thành số nguyên
        perm_oct = int(perm_hex, 16) & 0xFFF  # Lấy 12 bit cuối
        owner = (perm_oct >> 6) & 0x7
        group = (perm_oct >> 3) & 0x7
        other = perm_oct & 0x7
        
        # Binary features cho từng loại quyền
        features['owner_read'] = 1 if owner & 4 else 0
        features['owner_write'] = 1 if owner & 2 else 0
        features['owner_execute'] = 1 if owner & 1 else 0
        features['group_read'] = 1 if group & 4 else 0
        features['group_write'] = 1 if group & 2 else 0
        features['group_execute'] = 1 if group & 1 else 0
        features['other_read'] = 1 if other & 4 else 0
        features['other_write'] = 1 if other & 2 else 0
        features['other_execute'] = 1 if other & 1 else 0
        
        # Quyền đặc biệt
        features['has_setuid'] = 1 if perm_oct & 0x4000 else 0
        features['has_setgid'] = 1 if perm_oct & 0x2000 else 0
        features['has_sticky'] = 1 if perm_oct & 0x1000 else 0
        
        # Tổng hợp quyền
        features['is_world_writable'] = 1 if other & 2 else 0
        features['is_world_readable'] = 1 if other & 4 else 0
        features['is_world_executable'] = 1 if other & 1 else 0
        features['is_group_writable'] = 1 if group & 2 else 0
        features['is_owner_writable'] = 1 if owner & 2 else 0
        
    except:
        # Set default values nếu có lỗi
        for key in ['owner_read', 'owner_write', 'owner_execute',
                   'group_read', 'group_write', 'group_execute',
                   'other_read', 'other_write', 'other_execute',
                   'has_setuid', 'has_setgid', 'has_sticky',
                   'is_world_writable', 'is_world_readable', 'is_world_executable',
                   'is_group_writable', 'is_owner_writable']:
            features[key] = 0
    
    # 5. Xử lý os
    os_type = attr_dict.get('os', '')
    # One-hot encoding cho os
    features['is_linux'] = 1 if os_type == 'LINUX' else 0
    features['is_windows'] = 1 if os_type == 'WINDOWS' else 0
    
    # 6. Thêm các features kết hợp
    # Kết hợp path và permission
    features['is_system_writable'] = 1 if (features['is_system_path'] and features['is_world_writable']) else 0
    features['is_home_executable'] = 1 if (features['is_home_path'] and features['is_world_executable']) else 0
    
    # Kết hợp type và permission
    features['is_dir_writable'] = 1 if (features['type_5'] and features['is_world_writable']) else 0  # type_5 là FILE_OBJECT_DIR
    features['is_file_executable'] = 1 if (features['type_4'] and features['is_world_executable']) else 0  # type_4 là FILE_OBJECT_FILE
    
    # Kết hợp os và permission
    features['is_linux_world_writable'] = 1 if (features['is_linux'] and features['is_world_writable']) else 0
    features['is_windows_world_writable'] = 1 if (features['is_windows'] and features['is_world_writable']) else 0
    
    return features

def extract_node_features(node_type: str, attr_dict: dict) -> dict:
    """Trích xuất features cho từng loại node"""
    features = {
        'type_id': NODE_TYPE_MAP[node_type],
        'type_name': node_type,
        'label': int(attr_dict.get('label', 0))
    }
    
    if node_type == 'FILE':
        # Sử dụng hàm mới để xử lý FILE features
        file_features = extract_file_features(attr_dict)
        features.update(file_features)
    elif node_type == 'PROCESS':
        process_features = extract_process_features(attr_dict)
        features.update(process_features)
    elif node_type == 'MEMORY':
        memory_features = extract_memory_features(attr_dict)
        features.update(memory_features)
    elif node_type == 'FLOW':
        flow_features = extract_flow_features(attr_dict)
        features.update(flow_features)
    
    return features

def parse_graph_file(input_file: str, output_file: str):
    """Parse graph file với format mới"""
    nodes = {}
    edges = []
    mode = ''
    node_type_counter = Counter()
    edge_op_counter = Counter()
    line_buffer = ''  # Buffer để xử lý dòng bị cắt

    # Parse basic structure
    print(f"\n[+] Đang parse file {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                # Xử lý dòng bị cắt
                if line_buffer:
                    line = line_buffer + line
                    line_buffer = ''

                if line == '# NODES':
                    mode = 'node'
                    continue

                if line == '# EDGES':
                    mode = 'edge'
                    continue

                if mode == 'node':
                    try:
                        # Format mới: bất kỳ UUID {json_attributes}
                        match = re.match(r"([^\s]+)\s+(\{.*\})", line)
                        if not match:
                            # Nếu không match, có thể là dòng bị cắt
                            if '{' in line and '}' not in line:
                                line_buffer = line
                                continue
                            print(f"[!] Dòng node không đúng định dạng (line {line_num}): {line}")
                            continue

                        uuid, attr_str = match.groups()  # Giữ nguyên UUID với bất kỳ format nào
                        try:
                            attr_dict = json.loads(attr_str)
                        except json.JSONDecodeError:
                            # Nếu JSON không hợp lệ, có thể là dòng bị cắt
                            if '{' in attr_str and '}' not in attr_str:
                                line_buffer = line
                                continue
                            print(f"[!] JSON không hợp lệ (line {line_num}): {attr_str}")
                            continue

                        node_type = attr_dict.get('node_type')
                        if node_type not in NODE_TYPE_MAP:
                            print(f"[!] Node type không hợp lệ (line {line_num}): {node_type}")
                            continue
                            
                        node_info = extract_node_features(node_type, attr_dict)
                        nodes[uuid] = node_info  # Lưu node với UUID nguyên bản
                        node_type_counter[node_type] += 1
                    except Exception as e:
                        print(f"[!] Lỗi khi parse node (line {line_num}): {e}")
                        continue

                elif mode == 'edge':
                    try:
                        # Format edge mới với bất kỳ UUID
                        match = re.match(r"([^\s]+)\s*->\s*([^\s]+)\s+(\{.*\})", line)
                        if not match:
                            # Nếu không match, có thể là dòng bị cắt
                            if '{' in line and '}' not in line:
                                line_buffer = line
                                continue
                            print(f"[!] Dòng edge không đúng định dạng (line {line_num}): {line}")
                            continue

                        src, dst, attr_str = match.groups()  # Giữ nguyên UUID với bất kỳ format nào
                        try:
                            attr_dict = json.loads(attr_str)
                        except json.JSONDecodeError:
                            # Nếu JSON không hợp lệ, có thể là dòng bị cắt
                            if '{' in attr_str and '}' not in attr_str:
                                line_buffer = line
                                continue
                            print(f"[!] JSON không hợp lệ (line {line_num}): {attr_str}")
                            continue

                        operation = attr_dict.get('operation')
                        timestamp = int(attr_dict.get('timestamp', 0))
                        edge_op_counter[operation] += 1
                        
                        if operation in OPERATION_MAP:
                            edge_type = OPERATION_MAP[operation]
                            edges.append({
                                'src': src,  # Lưu source với UUID nguyên bản
                                'dst': dst,  # Lưu destination với UUID nguyên bản
                                'edge_type': edge_type,
                                'timestamp': timestamp,
                                'operation': operation
                            })
                        else:
                            print(f"[!] Operation không hợp lệ tại line {line_num}: {operation}")
                    except Exception as e:
                        print(f"[!] Lỗi khi parse edge (line {line_num}): {e}")
                        continue

    except FileNotFoundError:
        print(f"[!] Không tìm thấy file {input_file}")
        return
    except Exception as e:
        print(f"[!] Lỗi khi đọc file: {e}")
        return

    # Kiểm tra nếu không có node hoặc edge nào
    if not nodes:
        print("[!] Không tìm thấy node nào trong file")
        return
    if not edges:
        print("[!] Không tìm thấy edge nào trong file")
        return
        
    # Additional validations
    print(f"\n[+] Validating parsed data...")
    
    # Check node types distribution
    node_types = [node['type_name'] for node in nodes.values()]
    type_counts = Counter(node_types)
    print(f"  Node types: {dict(type_counts)}")
    
    if len(type_counts) < 2:
        print(f"[!] Warning: Chỉ có {len(type_counts)} node type. Cần ít nhất 2 types cho graph heterogeneous.")
    
    # Check labels distribution
    labels = [node['label'] for node in nodes.values()]
    label_counts = Counter(labels)
    print(f"  Label distribution: {dict(label_counts)}")
    
    if len(label_counts) < 2:
        print(f"[!] Warning: Chỉ có {len(label_counts)} class label. Cần ít nhất 2 classes cho classification.")
    
    # Check malicious ratio
    malicious_count = label_counts.get(1, 0)
    total_count = len(labels)
    malicious_ratio = malicious_count / total_count if total_count > 0 else 0
    print(f"  Malicious ratio: {malicious_ratio:.3f} ({malicious_count}/{total_count})")
    
    if malicious_ratio < 0.001:  # Less than 0.1%
        print(f"[!] Warning: Tỷ lệ malicious rất thấp ({malicious_ratio:.3f}). Model có thể khó học.")
    
    # Check edge connectivity
    connected_nodes = set()
    for edge in edges:
        connected_nodes.add(edge['src'])
        connected_nodes.add(edge['dst'])
    
    isolated_nodes = len(nodes) - len(connected_nodes)
    if isolated_nodes > 0:
        print(f"  Isolated nodes: {isolated_nodes} ({isolated_nodes/len(nodes):.2%})")
        if isolated_nodes / len(nodes) > 0.1:  # More than 10%
            print(f"[!] Warning: Nhiều isolated nodes ({isolated_nodes/len(nodes):.1%}). Graph có thể không connected tốt.")
    
    print(f"[✓] Data validation completed")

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
    if nodes:  # Chỉ in feature statistics nếu có nodes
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
    else:
        print("\n[!] Không thể lưu graph vì không có node nào")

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
    - Content features (node attributes)
    - Behavioral features (operation patterns)
    """
    
    # Calculate structural features
    calculate_operation_frequencies(nodes, edges)
    
    # 1. Temporal Activity Features
    node_activity = defaultdict(list)
    for edge in edges:
        node_activity[edge['src']].append(edge.get('timestamp_normalized', 0.0))
        node_activity[edge['dst']].append(edge.get('timestamp_normalized', 0.0))
    
    # 2. Content-based Features từ node attributes
    for node_id, node_data in nodes.items():
        # Lấy thông tin từ node attributes
        node_type = node_data.get('type_name', '')
        node_attrs = {k: v for k, v in node_data.items() 
                     if k not in ['type_id', 'type_name', 'label']}
        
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
        
        # Node type specific features
        if node_type == 'FILE':
            node_data['is_file'] = 1
            node_data['is_process'] = 0
            node_data['is_memory'] = 0
            node_data['is_flow'] = 0
        elif node_type == 'PROCESS':
            node_data['is_file'] = 0
            node_data['is_process'] = 1
            node_data['is_memory'] = 0
            node_data['is_flow'] = 0
        elif node_type == 'MEMORY':
            node_data['is_file'] = 0
            node_data['is_process'] = 0
            node_data['is_memory'] = 1
            node_data['is_flow'] = 0
        elif node_type == 'FLOW':
            node_data['is_file'] = 0
            node_data['is_process'] = 0
            node_data['is_memory'] = 0
            node_data['is_flow'] = 1
    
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
    parse_graph_file('data/oversampled_graph_final.txt', 'data/parsed_graph_data.pkl')
