import networkx as nx
import torch
import torch_geometric.utils as utils
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform


def compute_bfc(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Berechnet die Balanced Forman Curvature (BFC) nach Topping et al.

    (2022) für jede Kante im PyG-Graphen.

    Args:
        edge_index (torch.Tensor): [2, E] Tensor der Kanten.
        num_nodes (int): Gesamtzahl der Knoten.

    Returns:
        torch.Tensor: [E] Tensor mit den BFC-Krümmungswerten.
    """
    # 1. In NetworkX Graph umwandeln (für effiziente Nachbarschafts-Mengenoperationen)
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edge_index.t().tolist())

    degrees = dict(G.degree())
    curvatures = []

    # 2. Iteration über alle Kanten im PyG-Tensor
    for u, v in edge_index.t().tolist():
        d_u = degrees[u]
        d_v = degrees[v]

        # Sackgassen/Isolierte Kanten abfangen
        if d_u == 0 or d_v == 0:
            curvatures.append(0.0)
            continue

        # Basis Forman-Krümmung (ohne Zyklen)
        if d_u == 1 and d_v == 1:
            curvatures.append((2.0 / d_u) + (2.0 / d_v) - 2.0)
            continue

        neighbors_u = set(G.neighbors(u))
        neighbors_v = set(G.neighbors(v))

        # A. Dreiecke zählen: Gemeinsame Nachbarn
        triangles = neighbors_u.intersection(neighbors_v)
        num_tri = len(triangles)

        # B. 4-Zyklen zählen (Pfade u -> w1 -> w2 -> v ohne Dreiecke)
        nodes_u = neighbors_u - {v} - triangles
        nodes_v = neighbors_v - {u} - triangles

        gamma_max = 0
        for w1 in nodes_u:
            common_w2 = set(G.neighbors(w1)).intersection(nodes_v)
            if len(common_w2) > gamma_max:
                gamma_max = len(common_w2)

        # C. BFC-Formel aus Topping et al. (Gl. 3)
        d_max = max(d_u, d_v)
        d_min = min(d_u, d_v)

        ric = (
            (2.0 / d_u)
            + (2.0 / d_v)
            - 2.0
            + (2.0 * num_tri / d_max)
            + (num_tri / d_min)
            + (gamma_max / d_max)
        )

        curvatures.append(ric)

    return torch.tensor(curvatures, dtype=torch.float)


def sdrf_rewire(
    edge_index: torch.Tensor,
    num_nodes: int,
    max_iterations: int = 20,
    tau: float = 1.0,
    remove_edges: bool = False,
    removal_threshold: float = 0.8,
) -> torch.Tensor:
    """Führt das Stochastic Discrete Ricci Flow (SDRF) Rewiring nach Topping et al.

    (2022) aus.

    Args:
        edge_index (torch.Tensor): [2, E] Kanten-Tensor.
        num_nodes (int): Anzahl der Knoten.
        max_iterations (int): Maximale Anzahl hinzuzufügender Kanten.
        tau (float): Temperatur für Softmax-Sampling (höher = zufälliger, niedriger
            = gieriger).
        remove_edges (bool): Ob Kanten mit hoher Krümmung entfernt werden sollen.
        removal_threshold (float): Schwellenwert zum Entfernen von Kanten.

    Returns:
        torch.Tensor: Neuer, modifizierter edge_index Tensor.
    """
    # 1. Graph in NetworkX aufbauen
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edge_index.t().tolist())

    print('start rewiring')
    
    for it in range(max_iterations):
        current_edge_list = list(G.edges())
        if len(current_edge_list) == 0:
            break

        # Erstelle temporären Tensor für BFC-Berechnung
        current_edges = []
        for u, v in current_edge_list:
            current_edges.append([u, v])
            current_edges.append([v, u])
        temp_edge_index = torch.tensor(current_edges, dtype=torch.long).t()

        # Berechne aktuelle BFC für alle Kanten
        curvatures = compute_bfc(temp_edge_index, num_nodes)

        # Nimm nur den ersten Wert jedes ungerichteten Paars
        edge_curvatures = curvatures[::2]

        # Finde die Kante mit der geringsten (negativsten) Krümmung
        min_val, min_idx = torch.min(edge_curvatures, dim=0)
        u_min, v_min = current_edge_list[min_idx.item()]

        # 2. Suche Kandidaten-Kanten zum Hinzufügen (Distanz 2 Nachbarn von u_min und v_min)
        neighbors_u = set(G.neighbors(u_min))
        neighbors_v = set(G.neighbors(v_min))

        # Potenzielle neue Kanten (w1 in N(u_min), w2 in N(v_min), w1 != w2, keine existierende Kante)
        candidates = []
        for w1 in neighbors_u | {u_min}:
            for w2 in neighbors_v | {v_min}:
                if w1 != w2 and not G.has_edge(w1, w2):
                    candidates.append((w1, w2))

        if not candidates:
            break  # Keine passenden Kanten mehr möglich

        # 3. Bewerte jeden Kandidaten: Wie stark verbessert er die Krümmung der Engstelle (u_min, v_min)?
        scores = []
        for w1, w2 in candidates:
            G.add_edge(w1, w2)
            # Berechne BFC für die Engstelle neu
            # Vereinfachte/Lokale Schätzung der BFC-Änderung an (u_min, v_min)
            d_u = G.degree(u_min)
            d_v = G.degree(v_min)
            tri = len(set(G.neighbors(u_min)).intersection(set(G.neighbors(v_min))))
            score = (2.0 / d_u) + (2.0 / d_v) - 2.0 + (3.0 * tri / max(d_u, d_v))
            scores.append(score)
            G.remove_edge(w1, w2)

        # 4. Stochastisches Sampling über Softmax (Temperatur tau)
        scores_tensor = torch.tensor(scores, dtype=torch.float)
        probs = F.softmax(scores_tensor / tau, dim=0)
        sampled_idx = torch.multinomial(probs, num_samples=1).item()

        # Füge die ausgewählte Kante permanent hinzu
        best_w1, best_w2 = candidates[sampled_idx]
        G.add_edge(best_w1, best_w2)

        # 5. Optional: Entferne stark positiv gekrümmte Kanten
        if remove_edges:
            for idx, (u_e, v_e) in enumerate(current_edge_list):
                if edge_curvatures[idx] > removal_threshold and G.has_edge(u_e, v_e):
                    # Entferne nur, wenn der Graph dadurch nicht zersplittert
                    G.remove_edge(u_e, v_e)
                    if not nx.is_connected(G):
                        G.add_edge(u_e, v_e)  # Rückgängig machen

    # Erstelle finalen symmetrischen edge_index für PyG
    final_edges = []
    for u, v in G.edges():
        final_edges.append([u, v])
        final_edges.append([v, u])

    return (
        torch.tensor(final_edges, dtype=torch.long).t()
        if final_edges
        else edge_index
    )


class SDRFRewiring(BaseTransform):
    """PyTorch Geometric Transform für Stochastic Discrete Ricci Flow (SDRF) Rewiring.

    Wendet SDRF auf ein Data-Objekt an und aktualisiert data.edge_index.
    """

    def __init__(
        self,
        max_iterations: int = 20,
        tau: float = 1.0,
        remove_edges: bool = False,
        removal_threshold: float = 0.8,
    ):
        super().__init__()
        self.max_iterations = max_iterations
        self.tau = tau
        self.remove_edges = remove_edges
        self.removal_threshold = removal_threshold

    def forward(self, data: Data) -> Data:
        
        num_nodes = data.num_nodes
        if num_nodes is None:
            num_nodes = data.x.size(0) if data.x is not None else int(data.edge_index.max().item() + 1)

        # 2. SDRF Rewiring ausführen
        data.edge_index = sdrf_rewire(
            edge_index=data.edge_index,
            num_nodes=num_nodes,
            max_iterations=self.max_iterations,
            tau=self.tau,
            remove_edges=self.remove_edges,
            removal_threshold=self.removal_threshold,
        )
        
        data.curva = compute_bfc(data.edge_index, num_nodes)

        return data

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}(max_iterations={self.max_iterations},'
            f' tau={self.tau})'
        )