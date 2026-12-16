import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from rewritten_GCN import GCNConv
from torch_geometric.nn import GINConv,GATConv


def reset_parameters(w):
    stdv = 1. / math.sqrt(w.size(0))
    w.data.uniform_(-stdv, stdv) 

class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, seq, msk=None):
        if msk is None:
            return torch.mean(seq, 0)
        else:
            msk = torch.unsqueeze(msk, -1)
            return torch.sum(seq * msk, 0) / torch.sum(msk)

class MLP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MLP, self).__init__()
        
        self.linear1 = nn.Linear(in_channels, 2 * out_channels)
        self.linear2 = nn.Linear(2 * out_channels, out_channels)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = self.linear2(x)

        return x

def func_k(curve, weight_fct='exp'):
    k = [1, 2, 3, 4, 5, 6,7, 8, 9,10]

    for i in range(len(k)):
        if weight_fct == 'exp':
            #cur = 1/(1+torch.exp(-k[i]*curve))
            cur = (1+torch.exp(-k[i]*curve))/2                        
        elif weight_fct == 'lin':
            cur = torch.sigmoid(-k[i]*curve)
        if i == 0:
            Multi_curve = cur.unsqueeze(0).T
        else:
            Multi_curve = torch.cat((Multi_curve, cur.unsqueeze(0).T), 1)
        #Multi_curve = curve.unsqueeze(0).T

    return Multi_curve

"""def func_k(curve):
    return curve.unsqueeze(1)"""


class CGCN(nn.Module):
    def __init__(self, aggregator, feature, hidden1, hidden2, decoder1, dropout):
        super(CGCN, self).__init__()
        

        if aggregator == 'GCN':
            self.encoder_o1 = GCNConv(feature, hidden2)
            self.encoder_o2 = GCNConv(feature, hidden1)
            self.encoder_o_mid1 = GCNConv(hidden1, hidden1)   # Zwischen-Layer 1 (für 3 & 4 Layer)
            self.encoder_o_mid2 = GCNConv(hidden1, hidden1)
            self.encoder_o3 = GCNConv(hidden1, hidden2)

        self.decoder1 = nn.Linear(hidden2 * 4, decoder1)
        self.decoder2 = nn.Linear(decoder1, 1)
        
        self.lin1 = nn.Linear(10, 1)
        self.lin2 = nn.Linear(10, 1)
        self.lin3 = nn.Linear(10, 1)
        self.lin4 = nn.Linear(10, 1)

        self.dropout = dropout
        self.sigm = nn.Sigmoid()
        self.read = AvgReadout()

    def forward(self, data_o, idx, use_curvature=True, weight_fct = 'exp', layer=1):

        """x_o, adj = data_o.x, data_o.edge_index

        if use_curvature:
            curvature = data_o.curva
            curva1 = self.lin1(func_k(curvature))
            curva1 = F.dropout(curva1, self.dropout, training=self.training)
            x1_o = F.relu(self.encoder_o1(x_o, adj, curva1))
        else:
            x1_o = F.relu(self.encoder_o1(
                x_o,
                adj,
                torch.ones((adj.size(1), 1), device=x_o.device)
            ))"""
        
        x_o, adj,curvature = data_o.x, data_o.edge_index,data_o.curva
        #exp_curva = (1+torch.exp(curvature))/2
        curva1 = self.lin1(func_k(curvature, weight_fct))
        curva1_drop = F.dropout(curva1, self.dropout, training=self.training)

        if layer == 1:
            x1_o = F.relu(self.encoder_o1(x_o, adj, curva1_drop, use_curvature=use_curvature))
            x1_o = F.dropout(x1_o, self.dropout, training=self.training)
            
            entity1 = x1_o[idx[0]]
            entity2 = x1_o[idx[1]]

        elif layer == 2:
            # Layer 1
            x1_o = F.relu(self.encoder_o2(x_o, adj, curva1_drop, use_curvature=use_curvature))
            x1_o = F.dropout(x1_o, self.dropout, training=self.training)

            # Layer 2
            curva2 = self.lin2(func_k(curvature, weight_fct))
            curva2_drop = F.dropout(curva2, self.dropout, training=self.training)
            x2_o = F.relu(self.encoder_o3(x1_o, adj, curva2_drop, use_curvature=use_curvature))
            x2_o = F.dropout(x2_o, self.dropout, training=self.training)

            entity1 = x2_o[idx[0]]
            entity2 = x2_o[idx[1]]

        elif layer == 3:
            # Layer 1
            x1_o = F.relu(self.encoder_o2(x_o, adj, curva1_drop, use_curvature=use_curvature))
            x1_o = F.dropout(x1_o, self.dropout, training=self.training)

            # Layer 2
            curva2 = self.lin2(func_k(curvature, weight_fct))
            curva2_drop = F.dropout(curva2, self.dropout, training=self.training)
            x2_o = F.relu(self.encoder_o_mid1(x1_o, adj, curva2_drop, use_curvature=use_curvature))
            x2_o = F.dropout(x2_o, self.dropout, training=self.training)

            # Layer 3
            curva3 = self.lin3(func_k(curvature, weight_fct))
            curva3_drop = F.dropout(curva3, self.dropout, training=self.training)
            x3_o = F.relu(self.encoder_o3(x2_o, adj, curva3_drop, use_curvature=use_curvature))
            x3_o = F.dropout(x3_o, self.dropout, training=self.training)

            entity1 = x3_o[idx[0]]
            entity2 = x3_o[idx[1]]

        elif layer == 4:
            # Layer 1
            x1_o = F.relu(self.encoder_o2(x_o, adj, curva1_drop, use_curvature=use_curvature))
            x1_o = F.dropout(x1_o, self.dropout, training=self.training)

            # Layer 2
            curva2 = self.lin2(func_k(curvature, weight_fct))
            curva2_drop = F.dropout(curva2, self.dropout, training=self.training)
            x2_o = F.relu(self.encoder_o_mid1(x1_o, adj, curva2_drop, use_curvature=use_curvature))
            x2_o = F.dropout(x2_o, self.dropout, training=self.training)

            # Layer 3
            curva3 = self.lin3(func_k(curvature, weight_fct))
            curva3_drop = F.dropout(curva3, self.dropout, training=self.training)
            x3_o = F.relu(self.encoder_o_mid2(x2_o, adj, curva3_drop, use_curvature=use_curvature))
            x3_o = F.dropout(x3_o, self.dropout, training=self.training)

            # Layer 4
            curva4 = self.lin4(func_k(curvature, weight_fct))
            curva4_drop = F.dropout(curva4, self.dropout, training=self.training)
            x4_o = F.relu(self.encoder_o3(x3_o, adj, curva4_drop, use_curvature=use_curvature))
            x4_o = F.dropout(x4_o, self.dropout, training=self.training)

            entity1 = x4_o[idx[0]]
            entity2 = x4_o[idx[1]]

        else:
            raise ValueError('Number of layers must be 1, 2, 3, or 4.')
        

        
        
        add = entity1 + entity2
        product = entity1 * entity2
        concatenate = torch.cat((entity1, entity2), dim=1)
        final_feature = torch.cat((add, product, concatenate), dim=1)

        # decoder
        log = F.relu(self.decoder1(final_feature))
        log = self.decoder2(log)
        

        return log, entity1, entity2, final_feature, curva1
