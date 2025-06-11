import json
import networkx as nx
import matplotlib.pyplot as plt

def load_ontology(file_path):
    """ Đọc dữ liệu ontology từ file JSON """
    with open(file_path, 'r') as f:
        return json.load(f)

def draw_provenance_graph(ontology_data):
    """ Vẽ provenance graph từ ontology """
    G = nx.DiGraph()
    
    # Định nghĩa màu sắc cho các loại node
    node_colors_map = {
        "process": "lightblue",
        "file": "lightgreen",
        "network": "lightcoral"
    }
    
    node_colors = []
    pos = {}
    
    # Thêm nodes vào đồ thị
    for node in ontology_data["nodes"]:
        node_id = node["name"]
        G.add_node(node_id, node_type=node["node_type"])
        node_colors.append(node_colors_map.get(node["node_type"], "gray"))
    
    # Thêm edges vào đồ thị
    for edge in ontology_data["edges"]:
        G.add_edge(edge["subject"], edge["object"], operation=edge["operation"], timestamp=edge["timestamp"])
    
    # Xác định vị trí của các node
    pos = nx.spring_layout(G)
    
    # Vẽ đồ thị
    plt.figure(figsize=(10, 6))
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=800, font_size=8, 
            arrows=True, arrowstyle='->', arrowsize=15)
    
    # Gắn nhãn cạnh với thông tin hành động và thời gian
    edge_labels = {(u, v): f"{d['operation']}\n{d['timestamp']}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=6)
    
    plt.title("Provenance Graph")
    plt.show()

def main():
    input_file = "../log/json/ontology_output.json"
    ontology_data = load_ontology(input_file)
    draw_provenance_graph(ontology_data)

if __name__ == "__main__":
    main()