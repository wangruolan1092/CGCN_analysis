# curvature.py

import torch
import torch.nn as nn
import networkx as nx
from instantiation import Create_model       # function to create model
from data_preprocess import load_data           # your data loader
from parms_setting import settings            # your settings() function
from GraphRicciCurvature.OllivierRicci import OllivierRicci

def main():
    # ----------------------------
    # 1. Load arguments
    # ----------------------------
    args = settings()
    args.cuda = not getattr(args, 'no_cuda', False) and torch.cuda.is_available()

    # ----------------------------
    # 2. Load dataset
    # ----------------------------
    data_o, train_loader, val_loader, test_loader = load_data(args)

    # ----------------------------
    # 3. Create model and load best weights
    # ----------------------------
    model_max, _ = Create_model(args)  # optimizer not needed
    model_max.load_state_dict(torch.load("best_model.pth", map_location='cuda' if args.cuda else 'cpu'))
    model_max.eval()
    
    if args.cuda:
        model_max.cuda()
        data_o.to('cuda')

    # ----------------------------
    # 4. Prepare lists to store results
    # ----------------------------
    all_labels = []
    all_preds = []
    all_curvatures = []
    all_edges = []

    loss_fct = nn.BCELoss(reduction='none')

    # ----------------------------
    # 5. Build full graph for curvature
    # ----------------------------
    G_full = nx.Graph()
    # move edge_index to CPU before converting to numpy
    print(len(data_o.edge_index_total))
    edges = list(zip(data_o.edge_index_total[0].cpu().numpy(), data_o.edge_index_total[1].cpu().numpy()))
    G_full.add_edges_from(edges)
    # compute Ollivier-Ricci
    orc = OllivierRicci(G_full, alpha=0.5, verbose="ERROR")  # silent output
    orc.compute_ricci_curvature()

    # ----------------------------
    # 6. Loop over test loader
    # ----------------------------
    with torch.no_grad():
        for label, inp in test_loader:
            if args.cuda:
                label = label.cuda()

            output = model_max(data_o, inp)
            probs = torch.sigmoid(output).squeeze()

            # Store labels and predictions
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(probs.cpu().numpy())

            # Compute curvature for each test edge
            entity1, entity2 = inp
            curvatures = []
            for e1, e2 in zip(entity1, entity2):
                e1 = e1.item()
                e2 = e2.item()
                if G_full.has_edge(e1, e2):
                    curvatures.append(orc.G[e1][e2]["ricciCurvature"])
                else:
                    curvatures.append(0.0)  # edge missing in graph

            all_curvatures.extend(curvatures)
            all_edges.extend([(e1.item(), e2.item()) for e1, e2 in zip(entity1, entity2)])

    # ----------------------------
    # 7. Compute per-sample loss
    # ----------------------------
    all_labels_tensor = torch.tensor(all_labels, dtype=torch.float)
    all_preds_tensor = torch.tensor(all_preds, dtype=torch.float)
    per_sample_loss = loss_fct(all_preds_tensor, all_labels_tensor).numpy()

    # ----------------------------
    # 8. Sort by loss descending
    # ----------------------------
    sorted_indices = per_sample_loss.argsort()[::]

    # ----------------------------
    # 9. Print results sorted by highest loss
    # ----------------------------
    for idx in sorted_indices:
        print(f"Edge {all_edges[idx]}, Curvature: {all_curvatures[idx]:.4f}, "
              f"Pred: {all_preds[idx]:.4f}, Label: {all_labels[idx]}, Loss: {per_sample_loss[idx]:.4f}")

if __name__ == "__main__":
    main()