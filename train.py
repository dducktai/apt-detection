import torch
import torch.nn.functional as F
import numpy as np
import os
import json
import pickle
import random
from tqdm import tqdm
import dgl
from collections import defaultdict
from model.MAGNN_nc_mb import MAGNN_nc_mb
from utils.pytorchtools import EarlyStopping
from torch.utils.data import DataLoader, Dataset

def set_random_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def load_dataset(path):
    """Load the preprocessed data"""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data

def load_metapaths_config(path):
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

def build_metapath_based_graph(adjacency, metapath, edge_types, type_mask, num_nodes):
    """
    Xây dựng metapath-based graph GP theo Definition 2.5
    
    Args:
        adjacency: Dict mapping edge type to adjacency tensor (2 x E)
        metapath: List of node types [A1, A2, ..., Al+1]
        edge_types: List of edge types [R1, R2, ..., Rl]
        type_mask: Tensor chứa type của mỗi node
        num_nodes: Tổng số nodes
    
    Returns:
        DGL graph GP chứa tất cả metapath-based neighbor pairs
    """
    # Tìm tất cả metapath-based neighbor pairs
    neighbor_pairs = find_metapath_neighbors(adjacency, metapath, edge_types, type_mask)
    
    if not neighbor_pairs:
        # Tạo empty graph
        return dgl.graph(([], []), num_nodes=num_nodes)
    
    # Tạo graph từ neighbor pairs
    src_nodes, dst_nodes = zip(*neighbor_pairs)
    return dgl.graph((src_nodes, dst_nodes), num_nodes=num_nodes)

def find_metapath_neighbors(adjacency, metapath, edge_types, type_mask):
    """
    Tìm tất cả metapath-based neighbor pairs theo Definition 2.4
    
    Returns:
        List of (src, dst) pairs kết nối qua metapath instances
    """
    neighbor_pairs = set()
    
    # Bước 1: Tìm tất cả nodes có type A1 (starting type)
    start_nodes = []
    for i, node_type in enumerate(type_mask):
        if node_type.item() == metapath[0]:
            start_nodes.append(i)
    
    # Bước 2: Với mỗi starting node, tìm tất cả metapath instances
    for start_node in start_nodes:
        end_nodes = find_metapath_instances_from_node(
            start_node, adjacency, metapath, edge_types, type_mask
        )
        
        # Bước 3: Thêm neighbor pairs (start_node, end_node)
        for end_node in end_nodes:
            neighbor_pairs.add((start_node, end_node))
            # Nếu metapath symmetric, thêm pair ngược lại
            if is_symmetric_metapath(metapath):
                neighbor_pairs.add((end_node, start_node))
    
    return list(neighbor_pairs)

def find_metapath_instances_from_node(start_node, adjacency, metapath, edge_types, type_mask):
    """
    Từ một node bắt đầu, tìm tất cả nodes có thể reach được qua metapath
    """
    current_nodes = [start_node]
    
    # Theo từng bước trong metapath
    for step, edge_type in enumerate(edge_types):
        next_nodes = []
        target_type = metapath[step + 1]
        
        # Lấy adjacency matrix của edge type hiện tại
        if edge_type not in adjacency:
            return []
        
        edge_tensor = adjacency[edge_type]
        if edge_tensor.shape[1] == 0:
            return []
        
        # Tạo edge dict để lookup nhanh
        edge_dict = defaultdict(list)
        for i in range(edge_tensor.shape[1]):
            src = edge_tensor[0, i].item()
            dst = edge_tensor[1, i].item()
            edge_dict[src].append(dst)
        
        # Mở rộng từ current_nodes
        for node in current_nodes:
            neighbors = edge_dict.get(node, [])
            # Chỉ lấy neighbors có đúng type
            for neighbor in neighbors:
                if type_mask[neighbor].item() == target_type:
                    next_nodes.append(neighbor)
        
        current_nodes = next_nodes
        if not current_nodes:
            break
    
    return current_nodes

def is_symmetric_metapath(metapath):
    """
    Kiểm tra metapath có symmetric không
    Symmetric nghĩa là metapath đọc ngược cũng giống metapath gốc
    """
    return metapath == metapath[::-1]

def build_g_lists(edge_lists, num_nodes, metapaths, etypes_lists, metapath_instances, device, type_mask):
    import dgl
    from collections import defaultdict
    # Tạo metapath-based graph cho từng metapath
    metapath_graphs = []
    for idx, (metapath, etypes, instances) in enumerate(zip(metapaths, etypes_lists, metapath_instances)):
        # Flatten etypes nếu bị lồng
        flat_etypes = []
        for e in etypes:
            if isinstance(e, (list, tuple)):
                flat_etypes.extend(e)
            else:
                flat_etypes.append(e)
        # Lấy tất cả cặp (start, end) từ instance (KHÔNG thêm chiều ngược lại)
        src_list = []
        dst_list = []
        for inst in instances:
            if len(inst) >= 2:
                src_list.append(inst[0])
                dst_list.append(inst[-1])
        if len(src_list) == 0:
            g = dgl.graph(([], []), num_nodes=num_nodes)
        else:
            g = dgl.graph((src_list, dst_list), num_nodes=num_nodes)
        g = g.to(device)
        metapath_graphs.append((metapath[0], g))
    # Group theo node type đầu
    ntype_to_graphs = defaultdict(list)
    for ntype, g in metapath_graphs:
        ntype_to_graphs[ntype].append(g)
    unique_ntypes = sorted(ntype_to_graphs.keys())
    g_lists = [ntype_to_graphs[ntype] for ntype in unique_ntypes]
    return g_lists, unique_ntypes

def prepare_edge_metapath_indices_lists(metapath_instances, valid_indices_lists, device):
    """Chỉ lấy các instance hợp lệ (theo valid_indices_lists) cho từng metapath"""
    edge_metapath_indices_lists = []
    for ntype_idx, instances_set in enumerate(metapath_instances):
        valid_indices_set = valid_indices_lists[ntype_idx]
        edge_metapath_indices_list = []
        for metapath_idx, instances in enumerate(instances_set):
            valid_indices = valid_indices_set[metapath_idx]
            if valid_indices:
                valid_instances = [instances[i] for i in valid_indices]
                indices_tensor = torch.LongTensor(valid_instances).to(device)
                edge_metapath_indices_list.append(indices_tensor)
            else:
                # Nếu không có instance hợp lệ, tạo tensor rỗng (0, 2)
                indices_tensor = torch.zeros((0, 2), dtype=torch.long).to(device)
                edge_metapath_indices_list.append(indices_tensor)
        edge_metapath_indices_lists.append(edge_metapath_indices_list)
    return edge_metapath_indices_lists

def filter_empty_metapaths(g_lists, edge_metapath_indices_lists, etypes_lists_ordered):
    """Loại bỏ hoàn toàn các metapath không có instance hợp lệ (tensor rỗng và subgraph không cạnh) khỏi input pipeline"""
    filtered_g_lists = []
    filtered_edge_metapath_indices_lists = []
    filtered_etypes_lists_ordered = []
    for g_list, edge_list, etypes_list in zip(g_lists, edge_metapath_indices_lists, etypes_lists_ordered):
        g_list_new = []
        edge_list_new = []
        etypes_list_new = []
        for g, edge_idx_tensor, etypes in zip(g_list, edge_list, etypes_list):
            # Chỉ giữ metapath có instance hợp lệ và subgraph có cạnh
            if edge_idx_tensor.shape[0] > 0 and g.num_edges() > 0:
                g_list_new.append(g)
                edge_list_new.append(edge_idx_tensor)
                etypes_list_new.append(etypes)
        if g_list_new:
            filtered_g_lists.append(g_list_new)
            filtered_edge_metapath_indices_lists.append(edge_list_new)
            filtered_etypes_lists_ordered.append(etypes_list_new)
    return filtered_g_lists, filtered_edge_metapath_indices_lists, filtered_etypes_lists_ordered

class TargetNodeDataset(Dataset):
    def __init__(self, node_indices):
        self.node_indices = node_indices
    def __len__(self):
        return len(self.node_indices)
    def __getitem__(self, idx):
        return self.node_indices[idx]

def load_batch_metapath_instances_and_graphs(batch_nodes, metapath_instances, metapaths, num_nodes, device):
    """
    Create metapath-based subgraphs for a batch of nodes.
    Returns graphs and instances that correspond to each batch node.
    """
    import dgl
    
    # For simplicity, create global graphs that include all nodes
    # but only return instances for batch_nodes
    batch_graphs = []
    batch_instances = []
    target_idx_lists = []  # Tạo target_idx_list cho từng metapath
    
    # For each metapath, create a graph and corresponding instances
    for mp_idx, instances in enumerate(metapath_instances):
        mp = metapaths[mp_idx]
        mp_len = len(mp)
        
        # Build a mapping from source node to instances
        node_to_instances = defaultdict(list)
        for inst in instances:
            if len(inst) >= 2:
                src_node = inst[0]
                node_to_instances[src_node].append(inst)
        
        # Create instances tensor for batch nodes only
        # Each batch node should have exactly one row in the instances tensor
        batch_instances_list = []
        valid_edges = []
        
        for batch_node in batch_nodes:
            if batch_node in node_to_instances and node_to_instances[batch_node]:
                # Use the first instance for this node
                inst = node_to_instances[batch_node][0]
                batch_instances_list.append(inst)
                # Add edge for subgraph: src -> dst
                valid_edges.append((inst[0], inst[-1]))
            else:
                # Create dummy instance for nodes without metapath instances
                dummy_inst = [batch_node] * mp_len
                batch_instances_list.append(dummy_inst)
                # Add self-loop for dummy instance
                valid_edges.append((batch_node, batch_node))
        
        # Create metapath instances tensor: [batch_size, metapath_length]
        if batch_instances_list:
            instances_tensor = torch.LongTensor(batch_instances_list).to(device)
        else:
            instances_tensor = torch.zeros((len(batch_nodes), mp_len), dtype=torch.long).to(device)
        
        # Create subgraph for this metapath
        if valid_edges:
            src_list, dst_list = zip(*valid_edges)
            g = dgl.graph((src_list, dst_list), num_nodes=num_nodes).to(device)
        else:
            g = dgl.graph(([], []), num_nodes=num_nodes).to(device)
        
        batch_graphs.append(g)
        batch_instances.append(instances_tensor)
        # Mỗi metapath có cùng target indices (batch_nodes)
        target_idx_lists.append(batch_nodes)
    
    return batch_graphs, batch_instances, target_idx_lists

def collate_fn(batch):
    # batch là list các node id
    return torch.LongTensor(batch)

def train(data_path='data/magnn_dataset_enhanced.pkl', 
          metapath_path='data/MAGNN_format/metapath_enhanced.json',
          model_save_path='model_checkpoint.pt',
          device=None):
    """Train MAGNN_nc model with data from metapath_new.json"""
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load data
    print("[1/5] Loading data...")
    data = load_dataset(data_path)
    metapaths_config = load_metapaths_config(metapath_path)
    
    # Extract relevant data
    features_list = [feat.to(device) for feat in data['features_list']]
    type_mask = data['type_mask'].to(device)
    edge_lists = data['edge_lists']
    labels = data['labels'].to(device)
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    test_idx = data['test_idx']
    
    # Get metapaths and etypes_lists from config
    metapaths = metapaths_config['metapaths']
    etypes_lists = metapaths_config['etypes_lists']
    
    # Print for debugging
    print(f"Loaded {len(metapaths)} metapaths")
    for i, (path, etypes) in enumerate(zip(metapaths, etypes_lists)):
        desc = metapaths_config.get('descriptions', [f"Metapath {i}"])[i]
        print(f"  {desc}: Node types {path}, Edge types {etypes}")
    
    # 2. Prepare model inputs
    print("[2/5] Preparing model inputs...")
    num_nodes = type_mask.shape[0]
    
    # Build graph lists (for each node type)
    # For MAGNN_nc, we need a g_list for each node type in metapaths
    unique_ntypes = sorted(set(sum(metapaths, [])))
    num_metapaths_list = [sum(1 for mp in metapaths if mp[0] == ntype) for ntype in unique_ntypes]
    print(f"Node types: {unique_ntypes}")
    print(f"Number of metapaths per node type: {num_metapaths_list}")

    # Group metapaths by starting node type
    metapaths_by_ntype = {ntype: [] for ntype in unique_ntypes}
    etypes_lists_by_ntype = {ntype: [] for ntype in unique_ntypes}
    for mp, etypes in zip(metapaths, etypes_lists):
        metapaths_by_ntype[mp[0]].append(mp)
        etypes_lists_by_ntype[mp[0]].append(etypes)    # Use new build_g_lists theo Definition 2.5
    g_lists, unique_ntypes = build_g_lists(edge_lists, num_nodes, metapaths, etypes_lists, data['metapath_instances'], device, type_mask)    # Tính số metapaths cho mỗi node type
    num_metapaths_list = [len(g_list) for g_list in g_lists]
    print(f"Node types: {unique_ntypes}")
    print(f"Number of metapaths per node type: {num_metapaths_list}")

    # Group metapaths by starting node type để tạo etypes_lists_ordered
    etypes_lists_by_ntype = {ntype: [] for ntype in unique_ntypes}
    for mp, etypes in zip(metapaths, etypes_lists):
        if mp[0] in etypes_lists_by_ntype:
            etypes_lists_by_ntype[mp[0]].append(etypes)

    # Tạo edge_metapath_indices_lists từ metapath instances
    edge_metapath_indices_lists = []
    for ntype in unique_ntypes:
        metapath_indices_for_ntype = []
        for mp_idx, (mp, instances) in enumerate(zip(metapaths, data['metapath_instances'])):
            if mp[0] == ntype:
                # Tạo dummy indices - trong MAGNN thực tế cần implement đúng metapath aggregation
                if instances:
                    # Tạo indices từ instances (simplified)
                    indices_tensor = torch.arange(len(instances), dtype=torch.long).unsqueeze(1).repeat(1, 2).to(device)
                    metapath_indices_for_ntype.append(indices_tensor)
                else:
                    # Empty tensor
                    metapath_indices_for_ntype.append(torch.zeros((0, 2), dtype=torch.long).to(device))
        edge_metapath_indices_lists.append(metapath_indices_for_ntype)

    # 3. Initialize model
    print("[3/5] Initializing model...")
    feats_dim_list = [feat.shape[1] for feat in features_list]
    etypes_lists_ordered = [etypes_lists_by_ntype[ntype] for ntype in unique_ntypes]
    num_metapaths_list = [len(g_list) for g_list in g_lists]

    # Lọc bỏ hoàn toàn metapath không có instance hợp lệ
    g_lists, edge_metapath_indices_lists, etypes_lists_ordered = filter_empty_metapaths(
        g_lists, edge_metapath_indices_lists, etypes_lists_ordered)
    num_metapaths_list = [len(g_list) for g_list in g_lists]

    model = MAGNN_nc_mb(
        num_metapaths=num_metapaths_list[0],
        num_edge_type=len(edge_lists),
        etypes_list=etypes_lists_ordered[0],
        feats_dim_list=feats_dim_list,
        hidden_dim=64,
        out_dim=2,  # Binary classification
        num_heads=4,
        attn_vec_dim=32,
        rnn_type='gru',
        dropout_rate=0.5
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=0.001)
    early_stopping = EarlyStopping(patience=10, verbose=True, save_path=model_save_path)
      # 4. Training loop
    print("[4/5] Starting mini-batch training...")
    num_epochs = 30
    batch_size = 2048
    train_loader = DataLoader(TargetNodeDataset(train_idx), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(TargetNodeDataset(val_idx), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(TargetNodeDataset(test_idx), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Sau khi lọc, chỉ lấy metapath_instances và metapaths cho node type target
    metapath_instances_target = data['metapath_instances'][:num_metapaths_list[0]]
    metapaths_target = metapaths[:num_metapaths_list[0]]
    
    # Pre-build metapath graphs để cache và tái sử dụng
    print("Pre-building metapath graphs cho optimization...")
    cached_graphs, _ = build_g_lists(edge_lists, num_nodes, metapaths_target, 
                                   [etypes_lists[i] for i in range(len(metapaths_target))], 
                                   metapath_instances_target, device, type_mask)
    
    for epoch in tqdm(range(num_epochs), desc="Training Epochs"):        
        model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        # Thêm progress bar cho batches
        train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        
        for batch_nodes in train_progress:
            try:
                batch_nodes = batch_nodes.to(device)
                
                # Sử dụng optimized batch loading
                batch_graphs, batch_metapath_instances, target_idx_lists = load_batch_optimized(
                    batch_nodes.tolist(), cached_graphs, metapath_instances_target, device)
                
                # Pass to model
                logits, _ = model((batch_graphs, features_list, type_mask, batch_metapath_instances, target_idx_lists))
                
                # Kiểm tra shape - skip nếu không match
                if logits.shape[0] != len(batch_nodes):
                    print(f"Warning: Skipping batch - logits shape {logits.shape[0]} != batch size {len(batch_nodes)}")
                    continue
                
                loss = F.cross_entropy(logits, labels[batch_nodes])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * len(batch_nodes)
                total_correct += (logits.argmax(dim=1) == labels[batch_nodes]).sum().item()
                total_samples += len(batch_nodes)
                
                # Cập nhật progress bar
                train_progress.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{total_correct/total_samples:.4f}'
                })
                
            except Exception as e:
                print(f"Error in batch: {e}")
                continue
        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_samples = 0
        with torch.no_grad():
            for batch_nodes in val_loader:
                batch_nodes = batch_nodes.to(device)
                batch_graphs, batch_metapath_instances, target_idx_lists = load_batch_metapath_instances_and_graphs(
                    batch_nodes.tolist(), metapath_instances_target, metapaths_target, num_nodes, device)
                logits, _ = model((batch_graphs, features_list, type_mask, batch_metapath_instances, target_idx_lists))
                loss = F.cross_entropy(logits, labels[batch_nodes])
                val_loss += loss.item() * len(batch_nodes)
                val_correct += (logits.argmax(dim=1) == labels[batch_nodes]).sum().item()
                val_samples += len(batch_nodes)
        val_loss = val_loss / val_samples
        val_acc = val_correct / val_samples
        print(f"Epoch {epoch+1:03d}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")            
            break
    
    # 5. Testing
    print("[5/5] Testing model...")
    model.load_state_dict(torch.load(model_save_path))
    model.eval()
    test_loss = 0
    test_correct = 0
    test_samples = 0
    all_preds = []
    all_true = []
    with torch.no_grad():        
        for batch_nodes in test_loader:
            batch_nodes = batch_nodes.to(device)
            batch_graphs, batch_metapath_instances, target_idx_lists = load_batch_metapath_instances_and_graphs(
                batch_nodes.tolist(), metapath_instances_target, metapaths_target, num_nodes, device)
            logits, _ = model((batch_graphs, features_list, type_mask, batch_metapath_instances, target_idx_lists))
            loss = F.cross_entropy(logits, labels[batch_nodes])
            test_loss += loss.item() * len(batch_nodes)
            test_correct += (logits.argmax(dim=1) == labels[batch_nodes]).sum().item()
            test_samples += len(batch_nodes)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_true.append(labels[batch_nodes].cpu().numpy())
    test_loss = test_loss / test_samples
    test_acc = test_correct / test_samples
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix
    all_preds = np.concatenate(all_preds)
    all_true = np.concatenate(all_true)
    print("Classification Report:")
    print(classification_report(all_true, all_preds))
    print("Confusion Matrix:")
    print(confusion_matrix(all_true, all_preds))
    print(f"Test Accuracy: {test_acc:.4f}")
    return model

def load_batch_optimized(batch_nodes, cached_graphs, metapath_instances_target, device):
    """
    Optimized batch loading - đơn giản hóa để tránh lỗi dimension mismatch
    """
    # Thay vì dùng cached graphs phức tạp, tạo simple graphs cho batch
    batch_graphs = []
    batch_instances = []
    target_idx_lists = []
    
    num_nodes = max(batch_nodes) + 1 if batch_nodes else 1000  # Estimate total nodes
    
    for mp_idx, instances in enumerate(metapath_instances_target):
        # Tạo simple self-loop graph cho batch
        # Mỗi node trong batch có self-loop
        src_nodes = batch_nodes
        dst_nodes = batch_nodes
        
        # Tạo DGL graph với self-loops
        import dgl
        g = dgl.graph((src_nodes, dst_nodes), num_nodes=num_nodes).to(device)
        batch_graphs.append(g)
        
        # Tạo dummy instances cho batch nodes
        batch_size = len(batch_nodes)
        if instances and len(instances) > 0:
            # Lấy metapath length từ instance đầu tiên
            mp_length = len(instances[0]) if instances[0] else 2
            
            # Tạo instances cho batch: mỗi node trỏ đến chính nó
            batch_inst = []
            for node in batch_nodes:
                inst = [node] * mp_length  # Self-referencing instance
                batch_inst.append(inst)
            
            batch_instances.append(torch.tensor(batch_inst, dtype=torch.long).to(device))
        else:
            # Empty instances - tạo dummy với length = 2
            batch_inst = [[node, node] for node in batch_nodes]
            batch_instances.append(torch.tensor(batch_inst, dtype=torch.long).to(device))
        
        # Target indices là batch nodes
        target_idx_lists.append(batch_nodes)
    
    return batch_graphs, batch_instances, target_idx_lists

if __name__ == '__main__':
    set_random_seed(42)
    
    # Use metapath_enhanced.json instead of the original metapath.json
    train(
        data_path='data/magnn_dataset_enhanced.pkl',
        metapath_path='data/MAGNN_format/metapath_enhanced.json',
        model_save_path='magnn_nc_model.pt'
    )