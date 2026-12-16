import networkx as nx
import numpy as np
from networkx.algorithms import approximation as approx
from GraphRicciCurvature.OllivierRicci import OllivierRicci

def get_edge_neighborhood_subgraph(G, u, v):
    """Extrahiert die 1-Hop Nachbarschaft einer Kante (u, v)."""
    nodes = set([u, v]) | set(G.neighbors(u)) | set(G.neighbors(v))
    return G.subgraph(nodes).copy()

def compute_all_edge_metrics(G):
    edges = [tuple(sorted(e)) for e in G.edges()]
    nodes = list(G.nodes())
    
    # --- 1. GLOBALE NODE-METRIKEN (Mittelwert für Kanten) ---
    print("Berechne globale Node-Metriken...")
    G_ricci = G.copy()
    orc = OllivierRicci(G_ricci, alpha=0.5, verbose="ERROR")
    orc.compute_ricci_curvature()
    calc_G = orc.G
    deg = dict(G.degree())
    closeness = nx.closeness_centrality(G)
    deg_cent = nx.degree_centrality(G)
    avg_neigh_deg = nx.average_neighbor_degree(G)
    clustering = nx.clustering(G) # lokaler Clustering-Koeffizient pro Knoten
    
    try:
        L = nx.adjacency_spectrum(G)
        alpha = 0.9 * (1/max(L.real)) if max(L.real) > 0 else 0.1
        katz = nx.katz_centrality(G, alpha=alpha)
    except:
        katz = {n: 0 for n in nodes}
        
    try:
        eigen = nx.eigenvector_centrality(G, max_iter=1000)
    except:
        eigen = {n: 0 for n in nodes}

    # --- 2. KOMBINIERTE BERECHNUNG PRO KANTE ---
    print("Berechne kantenbasierte und subgraphbasierte Metriken...")
    edge_results = {}
    
    # Vorabberechnung für Kanten-Features
    ra_index = {tuple(sorted((u,v))): p for u, v, p in nx.resource_allocation_index(G, edges)}
    local_bridges = set(nx.local_bridges(G, with_span=False))

    for u, v in edges:
        e = (u, v)
        sub = get_edge_neighborhood_subgraph(G, u, v)
        
        # A) Node-basierte Mittelwerte (aus globaler Sicht)
        res = {
            "edge_id": (int(u), int(v)),
            "avg_degree": (deg[u] + deg[v]) / 2,
            "avg_closeness_centrality": (closeness[u] + closeness[v]) / 2,
            "avg_degree_centrality": (deg_cent[u] + deg_cent[v]) / 2,
            "avg_katz_centrality": (katz[u] + katz[v]) / 2,
            "avg_eigenvector_centrality": (eigen[u] + eigen[v]) / 2,
            "avg_neighbor_degree": (avg_neigh_deg[u] + avg_neigh_deg[v]) / 2,
            "avg_local_clustering": (clustering[u] + clustering[v]) / 2,
        }
        if u==v:
            res["ollivier_ricci_curvature"] = 0
        elif calc_G.has_edge(u, v):
            res["ollivier_ricci_curvature"] = (calc_G[u][v]["ricciCurvature"])
        elif calc_G.has_edge(v,u):
            res["ollivier_ricci_curvature"] = (calc_G[v][u]["ricciCurvature"])
        else:
            print('error ORC')
            res["ollivier_ricci_curvature"] = 0
        
        # B) Subgraph-basierte Metriken (1-Hop der Kante)
        if len(sub) > 0:
            # Basis-Stats des Subgraphen
            res["subgraph_num_nodes"] = sub.number_of_nodes()
            res["subgraph_num_edges"] = sub.number_of_edges()
            res["subgraph_density"] = nx.density(sub)
            res["subgraph_avg_clustering"] = nx.average_clustering(sub)
            
            # Group Degree Centrality für die Gruppe S = {u, v}
            # Anteil der Nicht-Gruppenmitglieder, die mit u oder v verbunden sind
            if len(sub) > 2:
                res["group_degree_centrality"] = nx.group_degree_centrality(sub, [u, v])
            else:
                res["group_degree_centrality"] = 0.0
            
            # Matching & Dominating Sets
            res["subgraph_min_maximal_matching_size"] = len(approx.min_maximal_matching(sub))
            res["subgraph_min_edge_dom_set_size"] = len(approx.min_edge_dominating_set(sub))
            
            # Treewidth & Connectivity
            tw, _ = approx.treewidth_min_degree(sub)
            res["subgraph_treewidth"] = tw
            #res["subgraph_node_connectivity"] = nx.node_connectivity(sub)
            
            # Mixing & Assortativity
            if sub.number_of_edges() > 0:
                #res["subgraph_dmm_mean"] = np.mean(nx.degree_mixing_matrix(sub, normalized=True))
                try:
                    val = nx.degree_assortativity_coefficient(sub)
                    res["subgraph_assortativity"] = val if not np.isnan(val) else 0.0
                except Exception:
                    res["subgraph_assortativity"] = 0.0
            else:
                #res["subgraph_dmm_mean"] = 0
                res["subgraph_assortativity"] = 0
                
            # Ramsey & Clique
            #max_clique_nodes = approx.max_clique(sub)
            #res["subgraph_max_clique_size"] = len(max_clique_nodes)
            #res["subgraph_ramsey_r2"] = len(max_clique_nodes) * len(approx.maximum_independent_set(sub))
            
            # Connectivity Stats
            conn_dict = nx.average_degree_connectivity(sub)
            res["subgraph_avg_degree_conn_max"] = conn_dict[max(conn_dict.keys())] if conn_dict else 0
            
            # Dominating Set / Vertex Cover (Approximation)
            for n in sub.nodes():
                if 'weight' not in sub.nodes[n]: sub.nodes[n]['weight'] = 1.0
            res["subgraph_min_weighted_dom_set"] = sum(sub.nodes[node]['weight'] for node in approx.min_weighted_dominating_set(sub, weight='weight'))
            res["subgraph_min_weighted_vertex_cover"] = sum(sub.nodes[node]['weight'] for node in approx.min_weighted_vertex_cover(sub, weight='weight'))

        # C) Edge-Direkt-Metriken
        res["resource_allocation_index"] = ra_index.get(e, 0)
        res["common_neighbors_count"] = len(list(nx.common_neighbors(G, u, v)))
        res["is_local_bridge"] = 1 if e in local_bridges else 0
        
        edge_results[e] = res

    return edge_results