import json
import networkx as nx
import matplotlib.pyplot as plt
from linux_event_ontology import load_audit_logs, parse_logs_to_ontology

def draw_provenance_graph(nodes, edges):
    """ Vẽ đồ thị provenance từ ontology """
    G = nx.DiGraph()
    node_colors = []
    
    color_map = {
        "process": "lightblue",
        "file": "lightgreen",
        "network": "lightcoral"
    }
    
    for node in nodes:
        node_type = node["node_type"].lower()
        if "process" in node_type:
            color = color_map["process"]
        elif "file" in node_type:
            color = color_map["file"]
        elif any(keyword in node_type for keyword in ["domain", "ip_address", "url", "session", "connection"]):
            color = color_map["network"]
        else:
            color = "gray"
        
        if node["name"] not in G:
            G.add_node(node["name"], node_type=node["node_type"])
            node_colors.append(color)
    
    for edge in edges:
        G.add_edge(edge["subject"], edge["object"], operation=edge["operation"], timestamp=edge["timestamp"])
    
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=800, font_size=6, 
            arrows=True, arrowstyle='->', arrowsize=15)
    
    edge_labels = {(u, v): f"{d['operation']}\n{d['timestamp']}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=4)
    
    plt.show()

def main():
    input_file = "../log/json/filtered_audit_logs.json"
    logs = load_audit_logs(input_file)
    nodes, edges = parse_logs_to_ontology(logs)
    draw_provenance_graph(nodes, edges)
    print('[✔] Draw provenance graph successfully')

if __name__ == "__main__":
    main()