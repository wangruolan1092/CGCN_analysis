import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.data import Data
from torch.utils.data import Dataset, DataLoader
from torch_geometric.utils import to_undirected
from utils import *
from GraphRicciCurvature.FormanRicci import FormanRicci
from GraphRicciCurvature.OllivierRicci import OllivierRicci
from indices import compute_all_edge_metrics
import pandas as pd
import igraph as ig
import leidenalg as la
from pathlib import Path

#from SDRF import compute_bfc, sdrf_rewire, SDRFRewiring


class Data_class(Dataset):
 
    def __init__(self, triple, curvature, cluster1=None, cluster2=None):
        self.entity1 = triple[:, 0]
        self.entity2 = triple[:, 1]
        self.label = triple[:, 2]
        self.curvature = curvature
        
        if cluster1 is None or cluster2 is None:
            if isinstance(triple, torch.Tensor):
                self.cluster1 = torch.full_like(triple[:, 0], float('inf'))
                self.cluster2 = torch.full_like(triple[:, 1], float('inf'))
            else:
                import numpy as np
                self.cluster1 = torch.tensor(np.full_like(triple[:, 0], float('inf'), dtype=np.float32))
                self.cluster2 = torch.tensor(np.full_like(triple[:, 1], float('inf'), dtype=np.float32))
        else: 
            cluster1_clean = [c if c is not None else -1 for c in cluster1]
            cluster2_clean = [c if c is not None else -1 for c in cluster2]
            
            self.cluster1 = torch.tensor(cluster1_clean) if not isinstance(cluster1, torch.Tensor) else cluster1
            self.cluster2 = torch.tensor(cluster2_clean) if not isinstance(cluster2, torch.Tensor) else cluster2

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):

        return self.label[index], (self.entity1[index], self.entity2[index]), self.curvature[index], (self.cluster1[index], self.cluster2[index])

def get_curvature(unique_entity, positive):
    #build graph
    G = nx.Graph()
    G.add_edges_from(positive)
    
    #adds self-loops
    for node in G.nodes:
        G.add_edge(node,node)
        
    #compute curvature
    orc = OllivierRicci(G, alpha=0.5, verbose="INFO")
    orc.compute_ricci_curvature()
    adj = sp.coo_matrix((np.ones(positive.shape[0]), (positive[:, 0], positive[:, 1])),
                        shape=(unique_entity, unique_entity), dtype=np.float32)
    adj_o = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    edges_o = adj_o.nonzero()
    edge_index_o = torch.tensor(np.vstack((edges_o[0], edges_o[1])), dtype=torch.long)
    
    edge_cuva = []
    for a in range(edge_index_o.shape[1]):
        #if self-loop assign value 0
        if edge_index_o[0,a] == edge_index_o[1,a]:
            edge_cuva.append(0)
        else:
            row = edge_index_o[0,a].numpy()
            col = edge_index_o[1,a].numpy()
            edge_cuva.append(orc.G[int(row)][int(col)]["ricciCurvature"])
    edge_cuva = torch.tensor(edge_cuva, dtype=torch.float)
    
    return edge_index_o, edge_cuva

#find a dict that for each node saves curvature values of all incident edges
def get_all_neighbors_curv(edge_index, edge_cuva):
    num_edges = edge_index.size(1)
    edge_ids = torch.arange(num_edges, device=edge_index.device)
    
    perm = edge_index[0].argsort()
    sorted_cuva = edge_cuva[perm]
    nodes, counts = torch.unique(edge_index[0][perm], return_counts=True)
    cuva_list = torch.split(sorted_cuva, counts.tolist())
    
    node_curv_dict = dict(zip(nodes.tolist(), cuva_list))
    return node_curv_dict

def get_all_neighbors_curv_stats(edge_index, edge_cuva):
    num_nodes = edge_index[0].max().item() + 1
    src_nodes = edge_index[0]

    ones = torch.ones_like(edge_cuva)
    lengths = torch.zeros(num_nodes, device=edge_index.device)
    lengths.scatter_add_(0, src_nodes, ones)
    
    means = torch.zeros(num_nodes, device=edge_index.device)
    means.scatter_reduce_(0, src_nodes, edge_cuva, reduce='mean', include_self=False)
    

    means_sq = torch.zeros(num_nodes, device=edge_index.device)
    means_sq.scatter_reduce_(0, src_nodes, edge_cuva ** 2, reduce='mean', include_self=False)
    variance = torch.clamp(means_sq - (means ** 2), min=0.0)
    stds = torch.sqrt(variance)
    bessel_correction = torch.where(lengths > 1, lengths / (lengths - 1), 0.0)
    stds = stds * torch.sqrt(bessel_correction)
    
    # only build dict for nodes which have edges
    active_nodes = torch.unique(src_nodes)
    active_nodes_list = active_nodes.tolist()
    means_list = means[active_nodes].tolist()
    stds_list = stds[active_nodes].tolist()
    lengths_list = lengths[active_nodes].tolist()
    processed_cuva = list(zip(means_list , stds_list, lengths_list))
    
    return dict(zip(active_nodes_list, processed_cuva))

#get theoretical curvature values of negative edges
def get_negatives(unique_entity, negative, positive, args, batch_size=5000):
    #build graph
    G = nx.Graph()
    G.add_edges_from(positive)
    
    #adds self-loops
    for node in list(G.nodes):
        G.add_edge(node, node)
        
    edge_cuva_neg = []
    
    #add batches of negative edges
    for i in range(0, len(negative), batch_size):
        print('batch', i)
        batch = negative[i : i + batch_size]
        new_edges = [(int(u), int(v)) for u, v in batch]
        G.add_edges_from(new_edges)
        orc = OllivierRicci(G, alpha=0.5, verbose="ERROR")
        orc.compute_ricci_curvature()
        
        for u, v in new_edges:
            if u == v:
                edge_cuva_neg.append(0.0)
            else:
                curvature = orc.G[u][v].get("ricciCurvature", 0.0)
                edge_cuva_neg.append(curvature)
        G.remove_edges_from(new_edges)

    edge_index_o_neg = torch.tensor(negative.T, dtype=torch.long)
    edge_cuva_neg = torch.tensor(edge_cuva_neg, dtype=torch.float)
    
    return edge_index_o_neg, edge_cuva_neg
    
def compute_leiden_clusters(edge_index):
    # 1. Sicherstellen, dass wir ein NumPy-Array / Tensor auf der CPU haben
    if hasattr(edge_index, 'detach'):
        arr = edge_index.detach().cpu().numpy()
    else:
        arr = np.array(edge_index)
        
    # 2. WICHTIG: Wenn die Form (2, N) ist, transponieren zu (N, 2)
    # Damit jede Zeile von 'arr' genau eine Kante [KnotenA, KnotenB] darstellt.
    if arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T

    # 3. Kanten-Tupel als saubere Strings erstellen
    edge_tuples = [(str(row[0]), str(row[1])) for row in arr]
    g = ig.Graph.TupleList(edge_tuples, directed=False)
    
    # 4. Leiden Algorithmus ausführen
    partition = la.find_partition(g, la.ModularityVertexPartition)
    
    # 5. Mapping erstellen
    node_to_cluster = {
        str(g.vs[i]["name"]): partition.membership[i] 
        for i in range(len(g.vs))
    }
    
    # 6. Listen der Knoten direkt aus den korrigierten Zeilen holen
    nodes1 = [str(row[0]) for row in arr]
    nodes2 = [str(row[1]) for row in arr]
    
    # Debug-Check (optional):
    missing = [n for n in nodes1 if n not in node_to_cluster]
    if missing:
        print(f"Achtung: Immer noch {len(missing)} fehlende Knoten!")
    
    # 7. Cluster zuordnen
    cluster1 = [node_to_cluster.get(n) for n in nodes1]
    cluster2 = [node_to_cluster.get(n) for n in nodes2]
        
    return cluster1, cluster2

#if fast==True no curvature values for negative edges in test sample will be computed
#those values will only be needed for analysis purposes
def load_data(args, val_ratio=0.1, test_ratio=0.2, fast=True):
    """Read data from path, convert data into loader, return features and symmetric adjacency"""
    # read data
    print('Loading {0} seed{1} dataset...'.format(args.in_file, args.seed))
    positive = np.loadtxt(args.in_file, dtype=np.int64)
    if positive[0].shape==1:
        unique_entity = positive[0]
    G_all = nx.Graph()
    G_all.add_edges_from(positive)
    degree_dict = dict(G_all.degree())
    
    #get number of nodes in case there are isolated nodes and it's marked at the beginning of the document
    with open(args.in_file, 'r') as f:
        first_line = f.readline()
        if first_line.startswith("#"):
            parts = first_line.split(":")
            unique_entity = int(parts[-1].strip())
        else: unique_entity = len(G_all.nodes)


    np.random.seed(args.seed)
    np.random.shuffle(positive)
    link_size = int(positive.shape[0] * args.network_ratio)
    positive = positive[:link_size]
    
    #get all edges and curvature values for the whole graph just for later analysis
    edge_index_o_total = []
    edge_cuva_total = []
    edge_index_o_total, edge_cuva_total = get_curvature(unique_entity, positive)
    
    # split data
    val_size = int(val_ratio * positive.shape[0])
    test_size = int(test_ratio * positive.shape[0])
    
    #add ground-truth value
    positive = np.concatenate([positive, np.ones(positive.shape[0], dtype=np.int64).reshape(positive.shape[0], 1)], axis=1)
    #get curvature of only train/val data to avoid data leakage
    train_positive = positive[: -(val_size + test_size)]
    val_positive = positive[: -test_size]
    edge_index_o, edge_cuva = get_curvature(unique_entity, train_positive[:,:2])
    edge_index_o_val, edge_cuva_val = get_curvature(unique_entity, val_positive[:,:2])
    
    # sample negative
    # adds negative edges for non interaction such that #neg=#pos
    negative_all = list(nx.non_edges(G_all))
    np.random.seed(args.seed)
    np.random.shuffle(negative_all)
    negative = np.asarray(negative_all[:positive.shape[0]])
    candidates = np.asarray(negative_all[:positive.shape[0]]*3)
    print("Train positive shape & type:", train_positive.shape, train_positive.dtype)
    print("Candidates shape & type:", candidates.shape, candidates.dtype)
    print("Sample candidate tuple types:", type(candidates[0][0]), type(candidates[0][1]))
    
    
    print("positve examples: %d, negative examples: %d." % (positive.shape[0], negative.shape[0]))

    
    adj_neg = sp.coo_matrix((np.ones(negative.shape[0]), (negative[:, 0], negative[:, 1])),
                        shape=(unique_entity, unique_entity), dtype=np.float32)
    adj_o_neg = adj_neg + adj_neg.T.multiply(adj_neg.T > adj_neg) - adj_neg.multiply(adj_neg.T > adj_neg)
    edges_o_neg = adj_o_neg.nonzero()
    edge_index_o_total_neg = torch.tensor(np.vstack((edges_o_neg[0], edges_o_neg[1])), dtype=torch.long)
    cluster1, cluster2 = compute_leiden_clusters(edge_index_o_total)
    cluster1_neg, cluster2_neg = compute_leiden_clusters(edge_index_o_total_neg)
    #print(cluster)
    
    #get curvature values of negative test edges for later analysis
    if not fast:
        edge_index_o_neg, edge_cuva_neg = get_negatives(unique_entity, negative[-test_size:], positive[:, :2], args)

    #add ground-truth value
    negative = np.concatenate([negative, np.zeros(negative.shape[0], dtype=np.int64).reshape(negative.shape[0], 1)], axis=1)
    
    num_train_pos = len(positive) - (val_size + test_size)
    if args.balanced:
        train_data = np.vstack((positive[: -(val_size + test_size)], negative_balanced[: num_train_pos]))
    else:
        train_data = np.vstack((positive[: -(val_size + test_size)], negative[: -(val_size + test_size)]))
    val_data = np.vstack((positive[-(val_size + test_size): -test_size], negative[-(val_size + test_size): -test_size]))
    test_data = np.vstack((positive[-test_size:], negative[-test_size:]))        

    
    #get curvature for data loader (so that it can be accessed in the test for analysis purposes)
    train_cuva = []
    edge_to_curv = {}
    for e in range(edge_index_o.shape[1]):
        u = edge_index_o[0, e].item()
        v = edge_index_o[1, e].item()
        key = tuple(sorted((int(u), int(v))))
        edge_to_curv[key] = edge_cuva[e].item()

    for e in range(positive[: -(val_size + test_size)].shape[0]):
        u, v = train_data[e][0].item(), train_data[e][1].item()
        key = tuple(sorted((u, v)))
        curv = edge_to_curv[key] 
        train_cuva.append(curv)
    train_cuva = torch.tensor(train_cuva, dtype=torch.float)
    inf_tensor = torch.full_like(train_cuva, float('inf'))
    train_cuva = torch.cat([train_cuva, inf_tensor], dim=0)
  
    val_cuva = []
    edge_to_curv = {}
    for e in range(edge_index_o_val.shape[1]):
        u = edge_index_o_val[0, e].item()
        v = edge_index_o_val[1, e].item()
        key = tuple(sorted((int(u), int(v))))
        edge_to_curv[key] = edge_cuva_val[e].item()

    for e in range(positive[-(val_size + test_size): -test_size].shape[0]):
        u, v = val_data[e][0].item(), val_data[e][1].item()
        key = tuple(sorted((u, v)))
        curv = edge_to_curv[key] 
        val_cuva.append(curv)
    val_cuva = torch.tensor(val_cuva, dtype=torch.float)
    inf_tensor = torch.full_like(val_cuva, float('inf'))
    val_cuva = torch.cat([val_cuva, inf_tensor], dim=0)
    
    #for the test data use curvature values for negative edges
    test_cuva = []
    test_cluster1 = []
    test_cluster2 = []
    test_cluster1_neg = []
    test_cluster2_neg = []
    edge_to_curv = {}
    edge_to_cluster1 = {}
    edge_to_cluster2 = {}
    edge_to_cluster1_neg = {}
    edge_to_cluster2_neg = {}
    for e in range(edge_index_o_total.shape[1]):
        u = edge_index_o_total[0, e].item()
        v = edge_index_o_total[1, e].item()
        key = tuple(sorted((int(u), int(v))))
        edge_to_curv[key] = edge_cuva_total[e].item()
        edge_to_cluster1[key] = cluster1[e]
        edge_to_cluster2[key] = cluster2[e]
    for e in range(edge_index_o_total_neg.shape[1]):
        u = edge_index_o_total_neg[0, e].item()
        v = edge_index_o_total_neg[1, e].item()
        key = tuple(sorted((int(u), int(v))))
        edge_to_cluster1_neg[key] = cluster1_neg[e]
        edge_to_cluster2_neg[key] = cluster2_neg[e]
        
    if fast:
        for e in range(positive[-test_size:].shape[0]):
            u, v = test_data[e][0].item(), test_data[e][1].item()
            key = tuple(sorted((u, v)))
            curv = edge_to_curv[key] 
            test_cuva.append(curv)
            temp_cluster1 = edge_to_cluster1[key]
            test_cluster1.append(temp_cluster1)
            temp_cluster2 = edge_to_cluster2[key]
            test_cluster2.append(temp_cluster2)
        for e in range(negative[-test_size:].shape[0]):
            e = e + positive[-test_size:].shape[0]
            u, v = test_data[e][0].item(), test_data[e][1].item()
            key = tuple(sorted((u, v)))
            temp_cluster1_neg = edge_to_cluster1_neg[key]
            test_cluster1_neg.append(temp_cluster1_neg)
            temp_cluster2_neg = edge_to_cluster2_neg[key]
            test_cluster2_neg.append(temp_cluster2_neg)
        test_cuva = torch.tensor(test_cuva, dtype=torch.float)
        inf_tensor = torch.full_like(test_cuva, float('inf'))
        test_cuva = torch.cat([test_cuva, inf_tensor], dim=0)
        test_cluster1 = torch.tensor(test_cluster1, dtype=torch.float)
        test_cluster1_neg = torch.tensor(test_cluster1_neg, dtype=torch.float)
        test_cluster1 = torch.cat([test_cluster1, test_cluster1_neg], dim=0)
        test_cluster2 = torch.tensor(test_cluster2, dtype=torch.float)
        test_cluster2_neg = torch.tensor(test_cluster2_neg, dtype=torch.float)
        test_cluster2 = torch.cat([test_cluster2, test_cluster2_neg], dim=0)
    else: #not yet implemented for cluster
        for e in range(edge_index_o_neg.shape[1]):
            u = edge_index_o_neg[0, e].item()
            v = edge_index_o_neg[1, e].item()
            key = tuple(sorted((int(u), int(v))))
            edge_to_curv[key] = edge_cuva_neg[e].item()
        
        for e in range(positive[-test_size:].shape[0]):
            u, v = test_data[e][0].item(), test_data[e][1].item()
            key = tuple(sorted((u, v)))
            temp_cluster1 = edge_to_cluster1[key]
            test_cluster1.append(temp_cluster1)
            temp_cluster2 = edge_to_cluster2[key]
            test_cluster2.append(temp_cluster2)
        
        for e in range(negative[-test_size:].shape[0]):
            e = e + positive[-test_size:].shape[0]
            u, v = test_data[e][0].item(), test_data[e][1].item()
            key = tuple(sorted((u, v)))
            temp_cluster1_neg = edge_to_cluster1_neg[key]
            test_cluster1_neg.append(temp_cluster1_neg)
            temp_cluster2_neg = edge_to_cluster2_neg[key]
            test_cluster2_neg.append(temp_cluster2_neg)
        
        for e in range(positive[-test_size:].shape[0]*2):
            u, v = test_data[e][0].item(), test_data[e][1].item()
            key = tuple(sorted((u, v)))
            curv = edge_to_curv[key] 
            test_cuva.append(curv)
        test_cuva = torch.tensor(test_cuva, dtype=torch.float)
        test_cluster1 = torch.tensor(test_cluster1, dtype=torch.float)
        test_cluster1_neg = torch.tensor(test_cluster1_neg, dtype=torch.float)
        test_cluster1 = torch.cat([test_cluster1, test_cluster1_neg], dim=0)
        test_cluster2 = torch.tensor(test_cluster2, dtype=torch.float)
        test_cluster2_neg = torch.tensor(test_cluster2_neg, dtype=torch.float)
        test_cluster2 = torch.cat([test_cluster2, test_cluster2_neg], dim=0)
        


    # build data loader
    params = {'batch_size': args.batch, 'shuffle': True, 'num_workers': args.workers, 'drop_last': True}

    #for safety reasons don't add curvature
    training_set = Data_class(train_data, train_cuva) #Data_class(train_data, train_cuva)
    train_loader = DataLoader(training_set, **params)

    validation_set = Data_class(val_data, val_cuva) #Data_class(val_data, torch.zeros(len(val_data)))
    val_loader = DataLoader(validation_set, **params)

    test_set = Data_class(test_data, test_cuva, test_cluster1, test_cluster2) #Data_class(test_data, test_cuva)
    test_loader = DataLoader(test_set, **params)
    
    # extract features, default is position
    print('Extracting features...')
    if args.feature_type == 'one_hot':
        features = np.eye(unique_entity)

    elif args.feature_type == 'uniform':
        np.random.seed(args.seed)
        features = np.random.uniform(low=0, high=1, size=(unique_entity, args.dimensions))

    elif args.feature_type == 'normal':
        np.random.seed(args.seed)
        features = np.random.normal(loc=0, scale=1, size=(unique_entity, args.dimensions))

    elif args.feature_type == 'position':
        adj = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                        shape=(unique_entity, unique_entity), dtype=np.float32)
        adj_o = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        features = adj_o.todense()

    elif args.feature_type == 'curvature':
        adj = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                        shape=(unique_entity, unique_entity), dtype=np.float32)
        adj_o = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        features = adj_o.todense()
        for i in range(edge_index_o.shape[1]):
            u = int(edge_index_o[0, i])
            v = int(edge_index_o[1, i])
        features[u, v] = (1+torch.exp(-edge_cuva[i]))/2  

    features_o = normalize(features)

    args.dimensions = features_o.shape[1]
    
    node_curv_dict = get_all_neighbors_curv(edge_index_o_total, edge_cuva_total)
    node_curv_dict_train = get_all_neighbors_curv(edge_index_o, edge_cuva)
    node_curv_stats_dict = get_all_neighbors_curv_stats(edge_index_o_total, edge_cuva_total)
    node_curv_stats_dict_train = get_all_neighbors_curv_stats(edge_index_o, edge_cuva)
    
    x_o = torch.tensor(features_o, dtype=torch.float)
    
    adj = sp.coo_matrix(
        (np.ones(train_positive.shape[0]),
         (train_positive[:, 0], train_positive[:, 1])),
        shape=(unique_entity, unique_entity),
        dtype=np.float32
    )

    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    
    edges = adj.nonzero()
    
    edge_index_o = torch.tensor(
        np.vstack((edges[0], edges[1])),
        dtype=torch.long
    )

    
    
    
    #data_o includes data about the test set, this should not and will not be used for prediction, but only for later analysis
    data_o = Data(x=x_o, edge_index=edge_index_o, edge_index_total=edge_index_o_total, curva=edge_cuva, curva_total=edge_cuva_total, node_curv_dict=node_curv_dict, node_curv_dict_train=node_curv_dict_train, node_curv_stats_dict=node_curv_stats_dict, node_curv_stats_dict_train = node_curv_stats_dict_train, num_nodes=unique_entity) #data_o includes data about the test set, this should not and will not be used for prediction, but only for later analysis
    
    
    print('Loading finished!')
    return data_o, train_loader, val_loader, test_loader
