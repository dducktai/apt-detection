import json
import networkx as nx
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)

SAFE_EVENT_TYPES = {"CONFIG_CHANGE", "DAEMON_START", "DAEMON_END", "SYSTEM_BOOT", "SYSTEM_SHUTDOWN"}
IGNORED_PROCESSES = {"/usr/bin/systemd", "/usr/bin/bash", "/usr/bin/cron"}

def load_audit_log(file_path):
    """Tải dữ liệu audit log từ file JSON."""
    with open(file_path, "r") as f:
        return json.load(f)

def add_node(graph, node_id, node_type, ttag=None):
    """Thêm nút vào đồ thị nếu node_id hợp lệ."""
    if node_id and node_type and node_id not in graph.nodes:
        graph.add_node(node_id, type=node_type, ttag=ttag)

def add_edge(graph, source, target, operation, timestamp, details=None):
    """Thêm cạnh vào đồ thị nếu source và target hợp lệ."""
    if source and target:
        graph.add_edge(source, target, operation=operation, timestamp=timestamp, details=details)

def build_provenance_graph(audit_logs):
    """Xây dựng đồ thị provenance từ audit log."""
    G = nx.DiGraph()
    
    for entry in audit_logs:
        timestamp = entry.get("timestamp", "Unknown Time")
        for event in entry.get("data", []):
            parts = event.split()
            event_type = next((p.split('=')[1] for p in parts if p.startswith("type=")), "UNKNOWN")
            subj = next((p.split('=')[1] for p in parts if p.startswith("pid=")), "UNKNOWN_PID")
            obj = next((p.split('=')[1] for p in parts if p.startswith("exe=")), "UNKNOWN_EXE")
            
            add_node(G, subj, "process")
            add_node(G, obj, "file", ttag=timestamp)
            add_edge(G, subj, obj, event_type, timestamp)
    
    return G

def draw_provenance_graph(G):
    """Vẽ đồ thị provenance."""
    plt.figure(figsize=(16, 9))
    pos = nx.spring_layout(G, k=0.5, iterations=50)  # Tăng khoảng cách giữa các nút
    
    # Gán màu sắc theo loại nút
    node_colors = []
    for node, attr in G.nodes(data=True):
        if attr['type'] == 'process':
            node_colors.append('lightblue')
        elif attr['type'] == 'file':
            node_colors.append('lightgreen')
        elif attr['type'] == 'network':
            node_colors.append('lightcoral')
        elif attr['type'] == 'dns':
            node_colors.append('yellow')
        else:
            node_colors.append('grey')
    
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=800, font_size=8, 
            arrows=True, arrowstyle='->', arrowsize=15)
    
    edge_labels = {(u, v): f"{d['operation']}\n{d['timestamp']}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=6)
    
    plt.title("Provenance Graph from Audit Logs")
    plt.show()

if __name__ == "__main__":
    audit_logs = load_audit_log("filtered_audit_log.json")
    G = build_provenance_graph(audit_logs)
    draw_provenance_graph(G)
