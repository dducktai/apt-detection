import torch
import torch.nn.functional as F
import numpy as np
import os
import json
import pickle
import random
from tqdm import tqdm
import dgl
from collections import defaultdict, deque
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score
from model.MAGNN_nc_mb import MAGNN_nc_mb
from utils.pytorchtools import EarlyStopping
from torch.utils.data import DataLoader, Dataset
from collections import Counter

# Import configuration
from config import DEFAULT_CONFIG as CONFIG

# Validate configuration
CONFIG.validate()

def set_random_seed(seed=None):
    """Set random seed for reproducibility"""
    seed = seed or CONFIG.RANDOM_SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    print(f"🎲 Đã thiết lập random seed: {seed}")

def load_dataset(path):
    """Load the preprocessed data with validation"""
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        # Validate required keys
        required_keys = ['features_list', 'type_mask', 'edge_lists', 'labels', 
                        'train_idx', 'val_idx', 'test_idx', 'metapath_instances']
        missing_keys = [key for key in required_keys if key not in data]
        if missing_keys:
            raise ValueError(f"Missing required keys in dataset: {missing_keys}")
        
        print(f"✅ Tải dataset thành công từ {path}")
        return data
    except Exception as e:
        print(f"❌ Lỗi khi tải dataset từ {path}: {e}")
        raise

def load_metapaths_config(path):
    """Load metapath configuration with improved validation"""
    try:
        with open(path, 'r') as f:
            config = json.load(f)
        
        # Validate config structure
        if 'metapaths' not in config:
            raise ValueError("Missing 'metapaths' key in config")
        
        # Convert metapath_enhanced.json format
        if isinstance(config['metapaths'], dict):
            metapaths = []
            etypes_lists = []
            descriptions = []
            
            node_type_mapping = config.get('node_type_mapping', {})
            node_type_mapping = {int(k): v for k, v in node_type_mapping.items()}
            
            for mp_name, mp_data in config['metapaths'].items():
                if not isinstance(mp_data, dict):
                    continue
                    
                node_types = mp_data.get('node_types', [])
                edge_types = mp_data.get('edge_types', [])
                description = mp_data.get('description', '')
                
                # Validate node types
                if all(nt in node_type_mapping for nt in node_types):
                    metapaths.append(node_types)
                    etypes_lists.append(edge_types)
                    descriptions.append(description)
                else:
                    print(f"Skipping metapath {mp_name} due to invalid node types")
            
            config['metapaths'] = metapaths
            config['etypes_lists'] = etypes_lists
            config['descriptions'] = descriptions
            config['node_type_mapping'] = node_type_mapping
        
        print(f"🛣️ Đã tải cấu hình metapath với {len(config['metapaths'])} metapath")
        return config
    except Exception as e:
        print(f"❌ Lỗi khi tải cấu hình metapath từ {path}: {e}")
        raise

def build_g_lists(edge_lists, num_nodes, metapaths, etypes_lists, metapath_instances, device, type_mask):
    """Build metapath-based graphs with improved memory efficiency"""
    print("🏗️ Đang xây dựng các graph dựa trên metapath...")
    
    metapath_graphs = []
    
    for idx, (metapath, etypes, instances) in enumerate(zip(metapaths, etypes_lists, metapath_instances)):
        if idx >= CONFIG.MAX_METAPATHS:
            print(f"⚠️ Giới hạn {CONFIG.MAX_METAPATHS} metapath để tiết kiệm bộ nhớ")
            break
            
        print(f"   🔄 Xử lý metapath {idx+1}: {metapath}")
        
        # Flatten nested etypes
        flat_etypes = []
        if isinstance(etypes, list):
            for etype in etypes:
                if isinstance(etype, (list, tuple)):
                    flat_etypes.extend(etype)
                else:
                    flat_etypes.append(etype)
        
        # Build edges more efficiently
        src_list, dst_list = [], []
        
        if instances:
            # Limit instances for memory efficiency
            max_instances = min(len(instances), num_nodes // 2)
            limited_instances = instances[:max_instances]
            
            for inst in limited_instances:
                if isinstance(inst, (list, tuple)) and len(inst) >= 2:
                    # Only add essential edges
                    for i in range(len(inst) - 1):
                        if inst[i] != inst[i+1]:
                            src_list.append(inst[i])
                            dst_list.append(inst[i+1])
        
        # Create DGL graph
        if src_list:
            # Remove duplicates efficiently
            edges = list(set(zip(src_list, dst_list)))
            if edges:
                src_final, dst_final = zip(*edges)
                g = dgl.graph((src_final, dst_final), num_nodes=num_nodes)
            else:
                g = dgl.graph(([], []), num_nodes=num_nodes)
        else:
            g = dgl.graph(([], []), num_nodes=num_nodes)
        
        g = g.to(device)
        start_node_type = metapath[0] if metapath else 0
        metapath_graphs.append((start_node_type, g))
        
        print(f"      ✅ Tạo graph với {g.num_edges()} edge cho node type {start_node_type}")
    
    # Group by node type
    ntype_to_graphs = defaultdict(list)
    for ntype, g in metapath_graphs:
        ntype_to_graphs[ntype].append(g)
    
    unique_ntypes = sorted(ntype_to_graphs.keys())
    g_lists = [ntype_to_graphs[ntype] for ntype in unique_ntypes]
    
    print(f"✅ Đã tạo danh sách graph: {len(g_lists)} loại node, {unique_ntypes}")
    return g_lists, unique_ntypes

class TargetNodeDataset(Dataset):
    def __init__(self, node_indices):
        self.node_indices = node_indices
    
    def __len__(self):
        return len(self.node_indices)
    
    def __getitem__(self, idx):
        return self.node_indices[idx]

def create_batch_graphs(batch_nodes, metapath_instances_target, device, metapaths=None):
    """Improved batch graph creation with proper metapath semantics preservation"""
    batch_graphs = []
    batch_instances = []
    target_idx_lists = []
    
    # Calculate num_nodes more safely
    if batch_nodes:
        max_node_id = max(batch_nodes)
        buffer_size = int(max_node_id * CONFIG.NODE_BUFFER_RATIO)
        num_nodes = max_node_id + max(buffer_size, 1000)
    else:
        num_nodes = 1000
    
    batch_node_set = set(batch_nodes)
    
    for mp_idx, instances in enumerate(metapath_instances_target):
        edge_list = []
        edge_instances = []
        
        # Determine expected metapath length for this specific metapath
        if metapaths and mp_idx < len(metapaths):
            expected_length = len(metapaths[mp_idx])
        else:
            # Fallback: infer from existing instances
            if instances and len(instances) > 0:
                expected_length = max(len(inst) for inst in instances if isinstance(inst, (list, tuple)))
            else:
                expected_length = 3  # Conservative fallback
        
        if instances:
            # More conservative instance selection
            relevant_instances = []
            for inst in instances:
                if (isinstance(inst, (list, tuple)) and len(inst) >= 2 and 
                    any(node in batch_node_set for node in inst[:min(2, len(inst))])):
                    relevant_instances.append(inst)
                    if len(relevant_instances) >= len(batch_nodes):
                        break
            
            # Create edges for each batch node
            for batch_node in batch_nodes:
                best_instance = None
                best_score = -1
                
                # Find best matching instance with improved scoring
                for inst in relevant_instances:
                    if batch_node in inst:
                        # Score based on position of batch_node and instance validity
                        score = 0
                        if inst[0] == batch_node:  # Prefer instances starting with batch_node
                            score += 10
                        if len(inst) == expected_length:  # Prefer instances with correct length
                            score += 5
                        if len(inst) >= expected_length:  # At least minimum length
                            score += 1
                        
                        if score > best_score:
                            best_score = score
                            best_instance = inst
                
                if best_instance:
                    # Preserve metapath semantics - don't truncate or pad arbitrarily
                    if len(best_instance) == expected_length:
                        # Perfect match - use as is
                        normalized_inst = list(best_instance)
                    elif len(best_instance) > expected_length:
                        # Too long - intelligently truncate while preserving start/end
                        if expected_length >= 2:
                            # Keep start node, end node, and evenly distribute middle nodes
                            start_node = best_instance[0]
                            end_node = best_instance[-1]
                            
                            if expected_length == 2:
                                normalized_inst = [start_node, end_node]
                            else:
                                # Select middle nodes at even intervals
                                middle_count = expected_length - 2
                                if middle_count > 0 and len(best_instance) > 2:
                                    middle_indices = []
                                    for i in range(1, middle_count + 1):
                                        idx = int(i * (len(best_instance) - 1) / (middle_count + 1))
                                        middle_indices.append(idx)
                                    
                                    middle_nodes = [best_instance[idx] for idx in middle_indices]
                                    normalized_inst = [start_node] + middle_nodes + [end_node]
                                else:
                                    normalized_inst = [start_node, end_node]
                        else:
                            normalized_inst = best_instance[:expected_length]
                    else:
                        # Too short - extend by repeating strategic nodes
                        normalized_inst = list(best_instance)
                        nodes_needed = expected_length - len(best_instance)
                        
                        if nodes_needed > 0:
                            # Extend by repeating the last unique node in the sequence
                            if len(best_instance) > 0:
                                last_node = best_instance[-1]
                                normalized_inst.extend([last_node] * nodes_needed)
                            else:
                                normalized_inst.extend([batch_node] * nodes_needed)
                    
                    # Ensure batch_node is appropriately positioned (prefer start)
                    if batch_node in normalized_inst and normalized_inst[0] != batch_node:
                        # Try to swap batch_node to start if it doesn't break semantics
                        batch_idx = normalized_inst.index(batch_node)
                        # Only swap if it won't create invalid self-loop at start
                        if len(normalized_inst) == 1 or normalized_inst[1] != normalized_inst[0]:
                            normalized_inst[0], normalized_inst[batch_idx] = normalized_inst[batch_idx], normalized_inst[0]
                    
                    # Create edge from first to last node (representing the complete metapath)
                    if len(normalized_inst) >= 2 and normalized_inst[0] != normalized_inst[-1]:
                        edge_list.append((normalized_inst[0], normalized_inst[-1]))
                        edge_instances.append(normalized_inst)
                    elif len(normalized_inst) >= 1:
                        # Single node or self-loop case
                        edge_list.append((normalized_inst[0], normalized_inst[0]))
                        edge_instances.append(normalized_inst)
                else:
                    # Create meaningful dummy instance with correct length
                    dummy_inst = [batch_node] + [batch_node] * (expected_length - 1)
                    edge_list.append((batch_node, batch_node))
                    edge_instances.append(dummy_inst)
        else:
            # No instances - create dummy instances with correct expected length
            for batch_node in batch_nodes:
                dummy_inst = [batch_node] * expected_length
                edge_list.append((batch_node, batch_node))
                edge_instances.append(dummy_inst)
        
        # Create DGL graph
        if edge_list:
            src_list, dst_list = zip(*edge_list)
            g = dgl.graph((src_list, dst_list), num_nodes=num_nodes).to(device)
            edge_metapath_indices = torch.LongTensor(edge_instances).to(device)
        else:
            g = dgl.graph(([], []), num_nodes=num_nodes).to(device)
            edge_metapath_indices = torch.zeros((0, expected_length), dtype=torch.long).to(device)
        
        # Ensure consistency with improved handling
        if edge_metapath_indices.shape[0] != g.num_edges():
            if g.num_edges() > 0:
                if edge_metapath_indices.shape[0] > 0:
                    # Intelligently handle mismatch
                    if edge_metapath_indices.shape[0] < g.num_edges():
                        # Need more instances - repeat the most representative one
                        if len(edge_instances) > 0:
                            # Find instance that contains most batch nodes
                            best_instance_idx = 0
                            best_coverage = 0
                            for i, inst in enumerate(edge_instances):
                                coverage = sum(1 for node in inst if node in batch_node_set)
                                if coverage > best_coverage:
                                    best_coverage = coverage
                                    best_instance_idx = i
                            
                            repeat_instance = edge_metapath_indices[best_instance_idx:best_instance_idx+1]
                        else:
                            repeat_instance = edge_metapath_indices[-1:]
                        
                        needed = g.num_edges() - edge_metapath_indices.shape[0]
                        repeated_instances = repeat_instance.repeat(needed, 1)
                        edge_metapath_indices = torch.cat([edge_metapath_indices, repeated_instances], dim=0)
                    else:
                        # Too many instances - trim to match
                        edge_metapath_indices = edge_metapath_indices[:g.num_edges()]
                else:
                    # Create dummy instances with proper dimensions
                    dummy_instances = torch.zeros((g.num_edges(), expected_length), dtype=torch.long, device=device)
                    if batch_nodes:
                        dummy_instances[:, :] = batch_nodes[0]
                    edge_metapath_indices = dummy_instances
        
        batch_graphs.append(g)
        batch_instances.append(edge_metapath_indices)
        target_idx_lists.append(batch_nodes)
    
    return batch_graphs, batch_instances, target_idx_lists

def collate_fn(batch):
    return torch.LongTensor(batch)

def calculate_class_weights(labels, train_idx):
    """Calculate class weights with improved handling"""
    train_labels = labels[train_idx]
    
    # Check if all train labels are valid (0 or 1 for binary classification)
    unique_train_labels = torch.unique(train_labels)
    if not all(label in [0, 1] for label in unique_train_labels):
        print(f"⚠️ Tập huấn luyện chứa nhãn không mong đợi: {unique_train_labels.tolist()}")
        # Filter to only binary labels
        valid_mask = (train_labels == 0) | (train_labels == 1)
        train_labels = train_labels[valid_mask]
        print(f"🔍 Đã lọc còn {len(train_labels)} mẫu huấn luyện hợp lệ")
    
    class_counts = torch.bincount(train_labels)
    total_samples = len(train_labels)
    
    # Add small epsilon to prevent division by zero
    class_counts = class_counts.float() + 1e-6
    
    # Calculate inverse frequency weights
    weights = 1.0 / class_counts
    weights = weights * len(class_counts) / weights.sum()
    
    print("⚖️ Class weights đã tính toán:")
    actual_counts = torch.bincount(train_labels)
    for i, (count, weight) in enumerate(zip(actual_counts, weights)):
        class_name = "Benign" if i == 0 else "Malicious"
        percentage = count / len(train_labels) * 100
        print(f"   {class_name}: Số lượng = {count:,}, Weight = {weight:.4f}, Tỷ lệ = {percentage:.2f}%")
    
    return weights

def safe_forward_pass(model, batch_data, labels, batch_nodes, class_weights):
    """Safe forward pass with proper error handling"""
    try:
        logits, _ = model(batch_data)
        
        if logits.shape[0] != len(batch_nodes):
            raise ValueError(f"Kích thước đầu ra không khớp: {logits.shape[0]} vs {len(batch_nodes)}")
        
        loss = F.cross_entropy(logits, labels[batch_nodes], weight=class_weights)
        
        if torch.isnan(loss) or torch.isinf(loss):
            raise ValueError("Phát hiện Loss NaN hoặc Inf")
        
        preds = logits.argmax(dim=1)
        return loss, preds, logits
        
    except Exception as e:
        print(f"❌ Forward pass thất bại: {e}")
        return None, None, None

def analyze_dataset_labels(labels, type_mask, train_idx, val_idx, test_idx):
    """Analyze dataset labels and detect inconsistencies"""
    print("\n🔍 PHÂN TÍCH NHÃN DATASET")
    print("="*50)
    
    # Basic stats
    total_nodes = len(labels)
    print(f"📊 Tổng số node trong dataset: {total_nodes:,}")
    
    # Check unique labels
    unique_labels = torch.unique(labels)
    print(f"🏷️ Các giá trị nhãn duy nhất: {unique_labels.tolist()}")
    
    # Count each label
    label_counts = {}
    for label in unique_labels:
        count = (labels == label).sum().item()
        label_counts[label.item()] = count
        print(f"   Nhãn {label.item()}: {count:,} node ({count/total_nodes*100:.2f}%)")
    
    # Check for missing/invalid labels
    if len(unique_labels) > 2:
        print(f"⚠️ Mong đợi phân loại nhị phân nhưng tìm thấy {len(unique_labels)} nhãn duy nhất!")
    
    # Check if all labels are 0 or 1 for binary classification
    expected_labels = {0, 1}
    actual_labels = set(unique_labels.tolist())
    if not actual_labels.issubset(expected_labels):
        unexpected = actual_labels - expected_labels
        print(f"❌ Giá trị nhãn không mong đợi: {unexpected}")
    
    # Check train/val/test coverage
    all_split_indices = set()
    splits = {'train': train_idx, 'val': val_idx, 'test': test_idx}
    split_names = {'train': 'HUẤN LUYỆN', 'val': 'VALIDATION', 'test': 'KIỂM TRA'}
    
    for split_name, split_indices in splits.items():
        split_set = set(split_indices.tolist() if hasattr(split_indices, 'tolist') else split_indices)
        all_split_indices.update(split_set)
        
        # Check labels in this split
        split_labels = labels[split_indices]
        split_unique = torch.unique(split_labels)
        split_counts = {label.item(): (split_labels == label).sum().item() for label in split_unique}
        
        print(f"\n📋 Tập {split_names[split_name]}:")
        print(f"   Kích thước: {len(split_indices):,} node")
        for label, count in split_counts.items():
            label_name = "Benign" if label == 0 else "Malicious"
            print(f"   {label_name} ({label}): {count:,} node")
    
    # Check if all nodes are covered by splits
    total_split_nodes = len(all_split_indices)
    print(f"\n📈 Phủ sóng của các tập:")
    print(f"   Node trong các tập: {total_split_nodes:,}")
    print(f"   Tổng số node: {total_nodes:,}")
    
    if total_split_nodes < total_nodes:
        uncovered = total_nodes - total_split_nodes
        print(f"⚠️ {uncovered:,} node ({uncovered/total_nodes*100:.2f}%) không thuộc tập nào!")
        
        # Find uncovered nodes
        all_indices = set(range(total_nodes))
        uncovered_indices = all_indices - all_split_indices
        uncovered_labels = labels[list(uncovered_indices)]
        uncovered_unique = torch.unique(uncovered_labels)
        
        print("   Phân bố nhãn của node chưa được phủ sóng:")
        for label in uncovered_unique:
            count = (uncovered_labels == label).sum().item()
            label_name = "Benign" if label.item() == 0 else "Malicious"
            print(f"     {label_name} ({label.item()}): {count:,} node")
    
    # Check for overlaps between splits
    train_set = set(train_idx.tolist() if hasattr(train_idx, 'tolist') else train_idx)
    val_set = set(val_idx.tolist() if hasattr(val_idx, 'tolist') else val_idx)
    test_set = set(test_idx.tolist() if hasattr(test_idx, 'tolist') else test_idx)
    
    overlaps = []
    if train_set & val_set:
        overlaps.append(f"huấn luyện-validation: {len(train_set & val_set)}")
    if train_set & test_set:
        overlaps.append(f"huấn luyện-kiểm tra: {len(train_set & test_set)}")
    if val_set & test_set:
        overlaps.append(f"validation-kiểm tra: {len(val_set & test_set)}")
    
    if overlaps:
        print(f"⚠️ Phát hiện chồng chéo giữa các tập: {', '.join(overlaps)}")
    else:
        print("✅ Không phát hiện chồng chéo giữa các tập")
    
    # Node type analysis
    print(f"\n🔍 Phân tích loại node:")
    unique_types = torch.unique(type_mask)
    print(f"   Các loại node duy nhất: {unique_types.tolist()}")
    
    for node_type in unique_types:
        type_mask_bool = (type_mask == node_type)
        type_count = type_mask_bool.sum().item()
        type_labels = labels[type_mask_bool]
        type_unique_labels = torch.unique(type_labels)
        
        print(f"   🏷️ Loại node {node_type.item()}: {type_count:,} node")
        for label in type_unique_labels:
            label_count = (type_labels == label).sum().item()
            label_name = "Benign" if label.item() == 0 else "Malicious"
            print(f"      {label_name} ({label.item()}): {label_count:,} node")
    
    return {
        'total_nodes': total_nodes,
        'unique_labels': unique_labels.tolist(),
        'label_counts': label_counts,
        'split_coverage': total_split_nodes / total_nodes,
        'has_overlaps': len(overlaps) > 0,
        'uncovered_nodes': total_nodes - total_split_nodes if total_split_nodes < total_nodes else 0
    }

def train(data_path=None, 
          metapath_path=None,
          model_save_path=None,
          device=None):
    """Improved training function with better error handling and memory management"""
    
    # Use config defaults if not provided
    data_path = data_path or CONFIG.DEFAULT_DATA_PATH
    metapath_path = metapath_path or CONFIG.DEFAULT_METAPATH_PATH
    model_save_path = model_save_path or CONFIG.DEFAULT_MODEL_SAVE_PATH
    device = device or CONFIG.get_device()
    
    print(f"🖥️ Sử dụng thiết bị: {device}")
    
    # Load data with validation
    print("📂 Đang tải dataset...")
    data = load_dataset(data_path)
    metapaths_config = load_metapaths_config(metapath_path)
    
    # Extract and validate data
    features_list = [feat.to(device) for feat in data['features_list']]
    type_mask = data['type_mask'].to(device)
    edge_lists = data['edge_lists']
    labels = data['labels'].to(device)
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    test_idx = data['test_idx']
    
    # Validate data consistency
    assert len(features_list) > 0, "No features found"
    assert type_mask.shape[0] > 0, "Empty type mask"
    assert labels.shape[0] == type_mask.shape[0], "Labels and type_mask size mismatch"
    
    # Analyze dataset labels for potential issues
    dataset_analysis = analyze_dataset_labels(labels, type_mask, train_idx, val_idx, test_idx)
    
    # Check for critical issues
    if dataset_analysis['uncovered_nodes'] > 0:
        print(f"\n❌ Vấn đề nghiêm trọng: {dataset_analysis['uncovered_nodes']} node không được phủ sóng bởi các tập!")
        print("Điều này cho thấy vấn đề nghiêm trọng trong việc chuẩn bị dữ liệu.")
        
        # Ask user if they want to continue
        response = input("\nBạn có muốn tiếp tục huấn luyện bất chấp vấn đề này? (y/N): ")
        if response.lower() != 'y':
            print("❌ Huấn luyện bị hủy bỏ bởi người dùng.")
            return None
    
    if len(dataset_analysis['unique_labels']) > 2:
        print(f"\n❌ Mong đợi phân loại nhị phân nhưng tìm thấy {len(dataset_analysis['unique_labels'])} nhãn!")
        print("Model được cấu hình cho phân loại nhị phân.")
        return None
    
    # Calculate class weights
    class_weights = calculate_class_weights(labels, train_idx).to(device)
    
    # Get metapaths
    metapaths = metapaths_config['metapaths'][:CONFIG.MAX_METAPATHS]
    etypes_lists = metapaths_config['etypes_lists'][:CONFIG.MAX_METAPATHS]
    node_type_mapping = metapaths_config['node_type_mapping']
    
    print(f"📊 Dataset đã tải: {type_mask.shape[0]} node, {len(metapaths)} metapath")
    
    # Build graph lists
    num_nodes = type_mask.shape[0]
    g_lists, unique_ntypes = build_g_lists(
        edge_lists, num_nodes, metapaths, etypes_lists, 
        data['metapath_instances'][:CONFIG.MAX_METAPATHS], device, type_mask
    )
    
    if not g_lists:
        raise ValueError("Không có graph hợp lệ nào được tạo")
    
    num_metapaths_list = [len(g_list) for g_list in g_lists]
    print(f"🔗 Metapath cho mỗi loại node: {num_metapaths_list}")
    
    # Initialize model
    print("🤖 Đang khởi tạo model...")
    feats_dim_list = [feat.shape[1] for feat in features_list]
    total_metapaths = sum(num_metapaths_list)
    etypes_list_for_model = [[0]] * total_metapaths
    
    model = MAGNN_nc_mb(
        num_metapaths=total_metapaths,
        num_edge_type=len(edge_lists),
        etypes_list=etypes_list_for_model,
        feats_dim_list=feats_dim_list,
        hidden_dim=CONFIG.HIDDEN_DIM,
        out_dim=2,
        num_heads=CONFIG.NUM_HEADS,
        attn_vec_dim=CONFIG.ATTN_VEC_DIM,
        rnn_type='gru',
        dropout_rate=CONFIG.DROPOUT_RATE
    ).to(device)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=CONFIG.LEARNING_RATE, 
        weight_decay=CONFIG.WEIGHT_DECAY
    )
    early_stopping = EarlyStopping(patience=CONFIG.PATIENCE, verbose=True, save_path=model_save_path)
    
    # Training setup
    train_loader = DataLoader(
        TargetNodeDataset(train_idx), 
        batch_size=CONFIG.BATCH_SIZE, 
        shuffle=True, 
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        TargetNodeDataset(val_idx), 
        batch_size=CONFIG.BATCH_SIZE, 
        shuffle=False, 
        collate_fn=collate_fn
    )
    
    metapath_instances_target = data['metapath_instances'][:CONFIG.MAX_METAPATHS]
    best_val_f1 = 0
    
    # Lists to track loss over epochs for plotting
    train_losses = []
    val_losses = []
    
    print("\n🚀 BẮT ĐẦU HUẤN LUYỆN...")
    print("="*60)
    print(f"📦 Batch size: {CONFIG.BATCH_SIZE} (hiệu quả: {CONFIG.BATCH_SIZE * CONFIG.ACCUMULATION_STEPS})")
    
    for epoch in range(CONFIG.NUM_EPOCHS):
        # Training phase
        model.train()
        total_loss = 0
        successful_batches = 0
        all_train_preds = []
        all_train_true = []
        
        optimizer.zero_grad()
        accumulated_loss = 0
        
        for batch_idx, batch_nodes in enumerate(train_loader):
            try:
                batch_nodes = batch_nodes.to(device)
                
                if len(batch_nodes) == 0:
                    continue
                
                # Create batch data
                batch_graphs, batch_instances, target_idx_lists = create_batch_graphs(
                    batch_nodes.tolist(), metapath_instances_target, device, metapaths
                )
                
                if not batch_graphs or not batch_instances:
                    continue
                
                # Forward pass
                batch_data = (batch_graphs, features_list, type_mask, batch_instances, target_idx_lists)
                loss, preds, logits = safe_forward_pass(model, batch_data, labels, batch_nodes, class_weights)
                
                if loss is None:
                    continue
                
                # Backward pass with accumulation
                loss = loss / CONFIG.ACCUMULATION_STEPS
                loss.backward()
                accumulated_loss += loss.item()
                
                # Collect predictions
                all_train_preds.append(preds.cpu().numpy())
                all_train_true.append(labels[batch_nodes].cpu().numpy())
                
                # Update weights
                if (batch_idx + 1) % CONFIG.ACCUMULATION_STEPS == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CONFIG.MAX_GRAD_NORM)
                    optimizer.step()
                    optimizer.zero_grad()
                    total_loss += accumulated_loss
                    accumulated_loss = 0
                
                successful_batches += 1
                
                # Memory cleanup
                if batch_idx % CONFIG.MEMORY_CLEANUP_INTERVAL == 0:
                    del batch_graphs, batch_instances, target_idx_lists, loss, preds, logits
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
            except torch.cuda.OutOfMemoryError:
                print(f"💾 CUDA hết bộ nhớ tại batch {batch_idx}, bỏ qua...")
                optimizer.zero_grad()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"❌ Batch huấn luyện {batch_idx} thất bại: {e}")
                continue
        
        # Handle remaining gradients
        if accumulated_loss > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CONFIG.MAX_GRAD_NORM)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += accumulated_loss
        
        # Calculate training metrics
        if successful_batches > 0:
            avg_train_loss = total_loss / successful_batches
            all_train_preds = np.concatenate(all_train_preds)
            all_train_true = np.concatenate(all_train_true)
            train_f1 = f1_score(all_train_true, all_train_preds, average='weighted')
            print(f"📈 Epoch {epoch+1}/{CONFIG.NUM_EPOCHS}: Training Loss = {avg_train_loss:.4f}, Training F1 = {train_f1:.4f}")
        else:
            print(f"❌ Epoch {epoch+1}: Không có batch huấn luyện thành công nào")
            avg_train_loss = float('inf')
        
        # Record training loss
        train_losses.append(avg_train_loss if avg_train_loss != float('inf') else 0)
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_successful_batches = 0
        all_val_preds = []
        all_val_true = []
        
        with torch.no_grad():
            for batch_idx, batch_nodes in enumerate(val_loader):
                try:
                    batch_nodes = batch_nodes.to(device)
                    
                    if len(batch_nodes) == 0:
                        continue
                    
                    batch_graphs, batch_instances, target_idx_lists = create_batch_graphs(
                        batch_nodes.tolist(), metapath_instances_target, device, metapaths
                    )
                    
                    if not batch_graphs or not batch_instances:
                        continue
                    
                    batch_data = (batch_graphs, features_list, type_mask, batch_instances, target_idx_lists)
                    loss, preds, logits = safe_forward_pass(model, batch_data, labels, batch_nodes, class_weights)
                    
                    if loss is None:
                        continue
                    
                    val_loss += loss.item()
                    val_successful_batches += 1
                    
                    all_val_preds.append(preds.cpu().numpy())
                    all_val_true.append(labels[batch_nodes].cpu().numpy())
                    
                    # Memory cleanup
                    if batch_idx % CONFIG.MEMORY_CLEANUP_INTERVAL == 0:
                        del batch_graphs, batch_instances, target_idx_lists, loss, preds, logits
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                except Exception as e:
                    print(f"❌ Batch validation {batch_idx} thất bại: {e}")
                    continue
        
        # Calculate validation metrics
        if val_successful_batches > 0:
            avg_val_loss = val_loss / val_successful_batches
            all_val_preds = np.concatenate(all_val_preds)
            all_val_true = np.concatenate(all_val_true)
            val_f1 = f1_score(all_val_true, all_val_preds, average='weighted')
            print(f"         📊 Validation Loss = {avg_val_loss:.4f}, Validation F1 = {val_f1:.4f}")
            
            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                torch.save(model.state_dict(), model_save_path)
                print(f"         ✅ Đã lưu model tốt nhất (F1: {val_f1:.4f})")
        else:
            print("❌ Không có batch validation thành công nào")
            avg_val_loss = float('inf')
        
        # Record validation loss
        val_losses.append(avg_val_loss if avg_val_loss != float('inf') else 0)
        
        # Early stopping
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("⏹️ Early stopping được kích hoạt")
            break
    
    # Testing phase
    print("\n🧪 ĐANG KIỂM TRA MODEL...")
    print("="*60)
    model.load_state_dict(torch.load(model_save_path))
    model.eval()
    
    test_loader = DataLoader(
        TargetNodeDataset(test_idx), 
        batch_size=CONFIG.BATCH_SIZE, 
        shuffle=False, 
        collate_fn=collate_fn
    )
    
    test_loss = 0
    test_successful_batches = 0
    all_test_preds = []
    all_test_true = []
    all_test_probs = []
    all_test_node_indices = []  # Thêm để track node indices
    
    with torch.no_grad():
        for batch_idx, batch_nodes in enumerate(test_loader):
            try:
                batch_nodes = batch_nodes.to(device)
                
                if len(batch_nodes) == 0:
                    continue
                
                batch_graphs, batch_instances, target_idx_lists = create_batch_graphs(
                    batch_nodes.tolist(), metapath_instances_target, device, metapaths
                )
                
                if not batch_graphs or not batch_instances:
                    continue
                
                batch_data = (batch_graphs, features_list, type_mask, batch_instances, target_idx_lists)
                loss, preds, logits = safe_forward_pass(model, batch_data, labels, batch_nodes, class_weights)
                
                if loss is None:
                    continue
                
                test_loss += loss.item()
                test_successful_batches += 1
                
                probs = F.softmax(logits, dim=1)
                
                all_test_preds.append(preds.cpu().numpy())
                all_test_true.append(labels[batch_nodes].cpu().numpy())
                all_test_probs.append(probs[:, 1].cpu().numpy())
                all_test_node_indices.append(batch_nodes.cpu().numpy())  # Lưu node indices
                
                # Memory cleanup
                if batch_idx % CONFIG.MEMORY_CLEANUP_INTERVAL == 0:
                    del batch_graphs, batch_instances, target_idx_lists, loss, preds, logits, probs
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        
            except Exception as e:
                print(f"❌ Batch kiểm tra {batch_idx} thất bại: {e}")
                continue
    
    # Calculate final test metrics
    if test_successful_batches > 0:
        avg_test_loss = test_loss / test_successful_batches
        all_test_preds = np.concatenate(all_test_preds)
        all_test_true = np.concatenate(all_test_true)
        all_test_probs = np.concatenate(all_test_probs)
        all_test_node_indices = np.concatenate(all_test_node_indices)
        
        # Comprehensive metrics
        test_acc = (all_test_preds == all_test_true).mean()
        test_auc = roc_auc_score(all_test_true, all_test_probs)
        test_f1 = f1_score(all_test_true, all_test_preds, average='weighted')
        test_precision = precision_score(all_test_true, all_test_preds, average='weighted')
        test_recall = recall_score(all_test_true, all_test_preds, average='weighted')
        
        # Per-class metrics
        f1_per_class = f1_score(all_test_true, all_test_preds, average=None)
        precision_per_class = precision_score(all_test_true, all_test_preds, average=None)
        recall_per_class = recall_score(all_test_true, all_test_preds, average=None)
        
        # Confusion matrix
        cm = confusion_matrix(all_test_true, all_test_preds)
        
        # Phân tích FP và FN theo loại node
        print("\n" + "="*60)
        print("🔍 PHÂN TÍCH FALSE POSITIVE VÀ FALSE NEGATIVE THEO LOẠI NODE")
        print("="*60)
        
        # Tìm các node bị FP và FN
        false_positive_mask = (all_test_true == 0) & (all_test_preds == 1)  # Thực tế Benign, dự đoán Malicious
        false_negative_mask = (all_test_true == 1) & (all_test_preds == 0)  # Thực tế Malicious, dự đoán Benign
        
        fp_nodes = all_test_node_indices[false_positive_mask]
        fn_nodes = all_test_node_indices[false_negative_mask]
        
        print(f"📊 Tổng số False Positive: {len(fp_nodes):,} node")
        print(f"📊 Tổng số False Negative: {len(fn_nodes):,} node")
        
        # Lấy node type mapping từ config nếu có
        node_type_names = metapaths_config.get('node_type_mapping', {})
        if not node_type_names:
            # Tạo tên mặc định nếu không có mapping
            unique_types = torch.unique(type_mask).cpu().numpy()
            node_type_names = {int(t): f"Type_{t}" for t in unique_types}
        
        # Khởi tạo dictionaries
        fp_type_counts = {}
        fn_type_counts = {}
        
        # Thống kê FP theo loại node
        if len(fp_nodes) > 0:
            print(f"\n🔴 FALSE POSITIVE (Sự kiện bình thường được phân loại là sự kiện độc hại) - Phân bố theo loại node:")
            for node_idx in fp_nodes:
                node_type = type_mask[node_idx].item()
                type_name = node_type_names.get(node_type, f"Type_{node_type}")
                fp_type_counts[type_name] = fp_type_counts.get(type_name, 0) + 1
            
            # Sắp xếp theo số lượng giảm dần
            sorted_fp = sorted(fp_type_counts.items(), key=lambda x: x[1], reverse=True)
            for type_name, count in sorted_fp:
                percentage = count / len(fp_nodes) * 100
                print(f"  {type_name}: {count:,} node ({percentage:.2f}%)")
        else:
            print(f"\n🔴 FALSE POSITIVE: Không có node nào bị phân loại sai (FP)")
        
        # Thống kê FN theo loại node
        if len(fn_nodes) > 0:
            print(f"\n🔵 FALSE NEGATIVE (Sự kiện độc hại được phân loại là sự kiện bình thường) - Phân bố theo loại node:")
            for node_idx in fn_nodes:
                node_type = type_mask[node_idx].item()
                type_name = node_type_names.get(node_type, f"Type_{node_type}")
                fn_type_counts[type_name] = fn_type_counts.get(type_name, 0) + 1
            
            # Sắp xếp theo số lượng giảm dần
            sorted_fn = sorted(fn_type_counts.items(), key=lambda x: x[1], reverse=True)
            for type_name, count in sorted_fn:
                percentage = count / len(fn_nodes) * 100
                print(f"  {type_name}: {count:,} node ({percentage:.2f}%)")
        else:
            print(f"\n🔵 FALSE NEGATIVE: Không có node nào bị bỏ sót (FN)")
        
        # Thống kê tổng hợp theo loại node
        print(f"\n📈 TỔNG HỢP LỖI THEO LOẠI NODE:")
        all_error_types = set()
        all_error_types.update(fp_type_counts.keys())
        all_error_types.update(fn_type_counts.keys())
        
        if all_error_types:
            print("  Loại Node          | FP    | FN    | Tổng")
            print("  " + "-"*42)
            for type_name in sorted(all_error_types):
                fp_count = fp_type_counts.get(type_name, 0)
                fn_count = fn_type_counts.get(type_name, 0)
                total_errors = fp_count + fn_count
                print(f"  {type_name:<18} | {fp_count:<5} | {fn_count:<5} | {total_errors}")
        else:
            print("  ✅ Không có lỗi phân loại nào!")
        
        print("="*60)
        
        print("="*60)
        print("🎯 KẾT QUẢ ĐÁNH GIÁ CUỐI CÙNG")
        print("="*60)
        print(f"📈 Test Accuracy: {test_acc:.4f}")
        print(f"📈 Test AUC: {test_auc:.4f}")
        print(f"📈 Test F1 (Weighted): {test_f1:.4f}")
        print(f"📈 Test Precision (Weighted): {test_precision:.4f}")
        print(f"📈 Test Recall (Weighted): {test_recall:.4f}")
        
        print("\n📊 Metrics theo từng lớp:")
        class_names = ["Benign", "Malicious"]
        for i, class_name in enumerate(class_names):
            if i < len(f1_per_class):
                print(f"  {class_name}:")
                print(f"    F1: {f1_per_class[i]:.4f}")
                print(f"    Precision: {precision_per_class[i]:.4f}")
                print(f"    Recall: {recall_per_class[i]:.4f}")
        
        print("\n📊 Confusion Matrix:")
        print("        Predicted")
        print("Actual  Ben   Mal")
        for i, row in enumerate(cm):
            class_name = "Ben" if i == 0 else "Mal"
            print(f"{class_name}    {row[0]:4d}  {row[1]:4d}")
        
        # Save visualization with selected plots only
        try:
            import matplotlib.pyplot as plt
            from sklearn.metrics import roc_curve
            import seaborn as sns
            
            # Create visualization with 6 subplots including loss curve
            fig = plt.figure(figsize=(16, 14))
            gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.4)
            
            # 1. Overall Performance (top-left)
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.text(0.5, 0.7, 'AUC Score', ha='center', va='center', fontsize=16, fontweight='bold')
            ax1.text(0.5, 0.5, f'{test_auc:.4f}', ha='center', va='center', fontsize=24, fontweight='bold', color='red')
            color = 'green' if test_auc >= 0.8 else 'orange' if test_auc >= 0.7 else 'red'
            status = 'Excellent' if test_auc >= 0.9 else 'Good' if test_auc >= 0.8 else 'Fair' if test_auc >= 0.7 else 'Poor'
            ax1.text(0.5, 0.3, status, ha='center', va='center', fontsize=14, color=color, fontweight='bold')
            accuracy_text = f'Accuracy: {test_acc:.4f}'
            ax1.text(0.5, 0.1, accuracy_text, ha='center', va='center', fontsize=12, fontweight='bold')
            ax1.set_xlim(0, 1)
            ax1.set_ylim(0, 1)
            ax1.axis('off')
            ax1.set_title('Overall Performance', fontsize=14, fontweight='bold')
            
            # 2. ROC Curve (top-right)
            ax2 = fig.add_subplot(gs[0, 1])
            fpr, tpr, _ = roc_curve(all_test_true, all_test_probs)
            ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {test_auc:.4f})')
            ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
            ax2.set_xlim([0.0, 1.0])
            ax2.set_ylim([0.0, 1.05])
            ax2.set_xlabel('False Positive Rate')
            ax2.set_ylabel('True Positive Rate')
            ax2.set_title('ROC Curve')
            ax2.legend(loc="lower right")
            ax2.grid(True, alpha=0.3)
            
            # 3. Enhanced Confusion Matrix (middle-left)
            ax3 = fig.add_subplot(gs[1, 0])
            
            # Create custom color map for better visibility
            from matplotlib.colors import LinearSegmentedColormap
            colors = ['#f7f7f7', '#4575b4']  # Light gray to dark blue
            n_bins = 100
            cmap = LinearSegmentedColormap.from_list('custom', colors, N=n_bins)
            
            # Create the heatmap with enhanced styling
            sns.heatmap(cm, annot=False, fmt='d', cmap=cmap, ax=ax3,
                       xticklabels=['Benign', 'Malicious'],
                       yticklabels=['Benign', 'Malicious'],
                       cbar=True, 
                       linewidths=2, 
                       linecolor='white',
                       square=True,
                       cbar_kws={'shrink': 0.8})
            
            ax3.set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=20)
            ax3.set_xlabel('Predicted Class', fontsize=12, fontweight='bold')
            ax3.set_ylabel('Actual Class', fontsize=12, fontweight='bold')
            
            # Enhanced annotations with counts and percentages
            cm_percent = cm.astype('float') / cm.sum() * 100  # Overall percentage
            
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    count = cm[i, j]
                    overall_pct = cm_percent[i, j]
                    
                    # Choose text color based on background intensity
                    text_color = 'white' if count > cm.max() / 2 else 'black'
                    
                    # Main count (center)
                    ax3.text(j+0.5, i+0.5, f'{count:,}', 
                            ha='center', va='center', 
                            fontsize=18, fontweight='bold', 
                            color=text_color)
                    
                    # Overall percentage (bottom center)
                    ax3.text(j+0.5, i+0.75, f'({overall_pct:.1f}%)', 
                            ha='center', va='center', 
                            fontsize=11, style='italic',
                            color=text_color, alpha=0.8)
            
            # Add TN, FP, FN, TP labels at top of each cell
            tn, fp, fn, tp = cm.ravel()
            labels = [['TN', 'FP'], ['FN', 'TP']]
            
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    count = cm[i, j]
                    text_color = 'white' if count > cm.max() / 2 else 'black'
                    
                    # Add TN/FP/FN/TP label at top center of each cell
                    ax3.text(j+0.5, i+0.25, labels[i][j], 
                            ha='center', va='center', 
                            fontsize=14, fontweight='bold',
                            color=text_color,
                            bbox=dict(boxstyle='round,pad=0.3', 
                                    facecolor=(1.0, 1.0, 1.0, 0.4) if count > cm.max() / 2 else (0.0, 0.0, 0.0, 0.15),
                                    edgecolor='none'))
            
            # Improve tick labels
            ax3.tick_params(axis='both', which='major', labelsize=11, length=0)
            ax3.set_xticklabels(['Benign', 'Malicious'], rotation=0, fontweight='bold')
            ax3.set_yticklabels(['Benign', 'Malicious'], rotation=0, fontweight='bold')
            
            # 4. Per-Class Detailed Metrics (middle-right)
            ax4 = fig.add_subplot(gs[1, 1])
            x = np.arange(len(f1_per_class))
            width = 0.25
            ax4.bar(x - width, f1_per_class, width, label='F1', color='lightblue', alpha=0.8)
            ax4.bar(x, precision_per_class, width, label='Precision', color='lightgreen', alpha=0.8)
            ax4.bar(x + width, recall_per_class, width, label='Recall', color='lightcoral', alpha=0.8)
            ax4.set_xlabel('Class')
            ax4.set_ylabel('Score')
            ax4.set_title('Per-Class Detailed Metrics')
            ax4.set_xticks(x)
            ax4.set_xticklabels(['Benign', 'Malicious'])
            ax4.legend()
            ax4.set_ylim(0, 1)
            ax4.grid(True, alpha=0.3)
            
            # Add value labels on bars with better spacing
            for i, (f1, prec, rec) in enumerate(zip(f1_per_class, precision_per_class, recall_per_class)):
                ax4.text(i - width, f1 + 0.02, f'{f1:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
                ax4.text(i, prec + 0.02, f'{prec:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
                ax4.text(i + width, rec + 0.02, f'{rec:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            # Add margins for better spacing
            ax4.margins(x=0.15)
            
            # 5. Overall Performance Metrics (bottom-left)
            ax5 = fig.add_subplot(gs[2, 0])
            metrics_names = ['Accuracy', 'F1', 'Precision', 'Recall', 'AUC']
            metrics_values = [test_acc, test_f1, test_precision, test_recall, test_auc]
            bars = ax5.bar(metrics_names, metrics_values, color=['gold', 'skyblue', 'lightgreen', 'orange', 'red'])
            ax5.set_title('Overall Performance Metrics')
            ax5.set_ylabel('Score')
            ax5.set_ylim(0, 1)
            ax5.grid(True, alpha=0.3)
            
            # Add value labels on bars with better spacing
            for bar, value in zip(bars, metrics_values):
                ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                        f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
            
            # Rotate x-axis labels and add spacing
            ax5.tick_params(axis='x', rotation=35, labelsize=10)
            ax5.margins(x=0.1)  # Add margins to prevent crowding
            
            # 6. Training & Validation Loss Curve (bottom-right)
            ax6 = fig.add_subplot(gs[2, 1])
            epochs_range = range(1, len(train_losses) + 1)
            ax6.plot(epochs_range, train_losses, 'b-', label='Training Loss', linewidth=2, marker='o', markersize=4)
            ax6.plot(epochs_range, val_losses, 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
            ax6.set_xlabel('Epoch')
            ax6.set_ylabel('Loss')
            ax6.set_title('Training & Validation Loss')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
            
            # Set reasonable y-axis limits to better show the loss curve
            if train_losses and val_losses:
                all_losses = train_losses + val_losses
                valid_losses = [loss for loss in all_losses if loss != 0 and not np.isnan(loss) and not np.isinf(loss)]
                if valid_losses:
                    min_loss = min(valid_losses)
                    max_loss = max(valid_losses)
                    y_margin = (max_loss - min_loss) * 0.1
                    ax6.set_ylim(max(0, min_loss - y_margin), max_loss + y_margin)
            
            # Add final loss values as text
            if train_losses and val_losses:
                final_train_loss = train_losses[-1]
                final_val_loss = val_losses[-1]
                ax6.text(0.02, 0.98, f'Final Train Loss: {final_train_loss:.4f}', 
                        transform=ax6.transAxes, va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
                ax6.text(0.02, 0.85, f'Final Val Loss: {final_val_loss:.4f}', 
                        transform=ax6.transAxes, va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
            
            # Main title with better positioning
            fig.suptitle('MAGNN APT Detection - Comprehensive Evaluation Results', 
                        fontsize=16, fontweight='bold', y=0.97)
            
            # Use subplots_adjust instead of tight_layout to avoid compatibility warnings
            plt.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.08, hspace=0.4, wspace=0.3)
            
            plt.savefig('evaluation_results.png', dpi=300, bbox_inches='tight', pad_inches=0.3)
            print("📊 Biểu đồ đánh giá toàn diện (bao gồm đường cong Loss) đã lưu vào evaluation_results.png")
            
        except ImportError:
            print("⚠️ matplotlib không khả dụng - bỏ qua trực quan hóa")
        except Exception as e:
            print(f"❌ Không thể tạo trực quan hóa: {e}")
        
    else:
        print("❌ Không có batch kiểm tra thành công nào - không thể đánh giá model")
    
    print("✅ Huấn luyện và đánh giá đã hoàn thành!")
    return model

if __name__ == '__main__':
    set_random_seed()
    train() 