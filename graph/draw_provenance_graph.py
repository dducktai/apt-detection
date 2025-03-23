import json
import networkx as nx
import matplotlib.pyplot as plt

def load_ontology(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def draw_provenance_graph(ontology_data):
    G = nx.DiGraph()
    node_colors = []
    color_map = {"process": "lightblue", "file": "lightgreen", "network": "lightcoral"}
    
    for node in ontology_data["nodes"]:
        G.add_node(node["name"], node_type=node["node_type"])
        node_colors.append(color_map.get(node["node_type"], "gray"))
    
    for edge in ontology_data["edges"]:
        G.add_edge(edge["subject"], edge["object"], operation=edge["operation"], timestamp=edge["timestamp"])
    
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=800, font_size=6, 
            arrows=True, arrowstyle='->', arrowsize=15)
    
    edge_labels = {(u, v): f"{d['operation']}\n{d['timestamp']}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=4)
    
    plt.show()

def main():
    input_file = "../log/json/ontology_output.json"
    ontology_data = load_ontology(input_file)
    draw_provenance_graph(ontology_data)
    print('Draw P-graph successfully')

if __name__ == "__main__":
    main()
