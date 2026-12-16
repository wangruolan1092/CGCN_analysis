import numpy as np
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
from torch_geometric.utils import to_networkx

def evaluate_clustering(G, name="Graph"):
    # Bei unzusammenhängenden/gerichteten Graphen zu ungerichtet umwandeln
    G_undirected = G.to_undirected()
    
    # 1. Lokale Nachbarschaftsdichte
    avg_clustering = nx.average_clustering(G_undirected)
    
    # 2. Globale Dreiecksdichte
    transitivity = nx.transitivity(G_undirected)
    
    # 3. Community-Struktur (Louvain-Algorithmus)
    communities = louvain_communities(G_undirected)
    mod = modularity(G_undirected, communities)
    
    print(f"=== Results for: {name} ===")
    print(f"Average Clustering Coeff: {avg_clustering:.4f}")
    print(f"Transitivity:            {transitivity:.4f}")
    print(f"Modularity (Louvain):    {mod:.4f}")
    print(f"Anzahl Communities:      {len(communities)}\n")

if __name__ == '__main__':
    positive = np.loadtxt('data/HuRI-PPI.edgelist', dtype=np.int64)
    G_H = nx.Graph()
    G_H.add_edges_from(positive)
    evaluate_clustering(G_H,  'HuRIPPI')
    positive = np.loadtxt('data/PPT-Ohmnet.edgelist', dtype=np.int64)
    G_O = nx.Graph()
    G_O.add_edges_from(positive)
    evaluate_clustering(G_O,  'Ohmnet')
    positive = np.loadtxt('data/PP-Pathways.edgelist', dtype=np.int64)
    G_P = nx.Graph()
    G_P.add_edges_from(positive)
    evaluate_clustering(G_P,  'Pathways')
    positive = np.loadtxt('data/PP-Decagon.edgelist', dtype=np.int64)
    G_D = nx.Graph()
    G_D.add_edges_from(positive)
    evaluate_clustering(G_D,  'Decagon')