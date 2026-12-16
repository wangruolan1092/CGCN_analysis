import copy
import time
import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import degree
from instantiation import Create_model
from train import train_model, test

def train_pred_model(model, model_c, model_nc, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=False, weight_fct='exp'):
    m = torch.nn.Sigmoid() 
    loss_fct = torch.nn.BCELoss()
    loss_no_reduction = torch.nn.BCELoss(reduction='none')
    b_xent = nn.BCEWithLogitsLoss()
    loss_history = []
    max_auc = 0

    if args.cuda:
        model.to('cuda')
        data_o.to('cuda')
        
    # Train model
    t_total = time.time()
    model_max = copy.deepcopy(model)
    print('Start Training...')
    
    for epoch in range(args.epochs):
        t = time.time()
        y_pred_train = []
        y_label_train = []
        print('-------- Epoch ' + str(epoch + 1) + ' --------')
        
        for i, (label, inp, curv_batch) in enumerate(train_loader):
            if args.cuda:
                label = label.cuda()
                curv_batch = curv_batch.cuda()
            output_c, _, _, _ = model_c(data_o, inp, use_curvature=True, weight_fct=weight_fct)
            log_c = torch.squeeze(m(output_c))
            loss_simple_c = loss_no_reduction(log_c, label.float())
            output_nc, _, _, _ = model_nc(data_o, inp, use_curvature=False, weight_fct=weight_fct)
            log_nc = torch.squeeze(m(output_nc))
            loss_simple_nc = loss_no_reduction(log_nc, label.float())
            label_new = (loss_simple_c < loss_simple_nc)
            
            model.train()
            optimizer.zero_grad()
            output, e1, e2, edge_embedding = model(data_o,inp, use_curvature=use_curvature, weight_fct=weight_fct)
            log = torch.squeeze(m(output))
            loss1 = loss_fct(log, label_new.float())
            loss_simple = loss_no_reduction(log, label_new.float())
            loss_train = loss1
            loss_history.append(loss_train)
            loss_train.backward()
            optimizer.step()

            label_ids = label_new.to('cpu').numpy()
            y_label_train = y_label_train + label_ids.flatten().tolist()
            #y_pred_train = y_pred_train + output.flatten().tolist()
            y_pred_train = y_pred_train + log.flatten().tolist()

            if i % 100 == 0:
                print('epoch: ' + str(epoch + 1) + '/ iteration: ' + str(i + 1) + '/ loss_train: ' + str(
                    loss_train.cpu().detach().numpy()) )

        roc_train = roc_auc_score(y_label_train, y_pred_train)
        
        if not args.fastmode:
            roc_val, prc_val, f1_val, loss_val = test_pred_model(model, model_c, model_nc, val_loader, data_o, args, use_curvature=use_curvature, weight_fct=weight_fct, final_train=False)
            if roc_val > max_auc:
                model_max = copy.deepcopy(model)
                max_auc = roc_val
                

            print('epoch: {:04d}'.format(epoch + 1),
                      'loss_train: {:.4f}'.format(loss_train.item()),
                      'auroc_train: {:.4f}'.format(roc_train),
                      'loss_val: {:.4f}'.format(loss_val.item()),
                      'auroc_val: {:.4f}'.format(roc_val),
                      'auprc_val: {:.4f}'.format(prc_val),
                      'f1_val: {:.4f}'.format(f1_val),
                      'time: {:.4f}s'.format(time.time() - t))
        else:
            model_max = copy.deepcopy(model)

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()
                
    #plt.plot(loss_history)

    print("Optimization Finished!")
    print("Total time elapsed: {:.4f}s".format(time.time() - t_total))
    
    # Testing
    auroc_test, prc_test, f1_test, loss_test = test_pred_model(model_max, model_c, model_nc, test_loader, data_o, args, use_curvature=use_curvature, weight_fct=weight_fct, final_train=True)
    print('loss_test: {:.4f}'.format(loss_test.item()), 'auroc_test: {:.4f}'.format(auroc_test),
          'auprc_test: {:.4f}'.format(prc_test), 'f1_test: {:.4f}'.format(f1_test))
    #torch.save(model_max.state_dict(), "best_model.pth")
    #with open(args.out_file, 'a') as f:
    #    f.write('{0}\t{1}\t{2}\t{7}\t{3:.4f}\t{4:.4f}\t{5:.4f}\t{6:.4f}\n'.format(
    #        args.in_file[5:8], args.seed, args.aggregator, loss_test.item(), auroc_test, prc_test, f1_test, args.feature_type))

def test_pred_model(model, model_c, model_nc, loader, data_o, args, use_curvature=True, weight_fct='exp', final_train=False):
    m = torch.nn.Sigmoid()
    loss_fct = torch.nn.BCELoss()
    loss_no_reduction = torch.nn.BCELoss(reduction='none')
    b_xent = nn.BCEWithLogitsLoss()
    model.eval() #activates evaluation mode, e.g. no dropout
    y_pred = []
    y_label = []
    
    with torch.no_grad():
        for i, (label, inp, curv_batch) in enumerate(loader):
            if args.cuda:
                label = label.cuda()
            output_c, _, _, _ = model_c(data_o, inp, use_curvature=True, weight_fct=weight_fct)
            log_c = torch.squeeze(m(output_c))
            loss_simple_c = loss_no_reduction(log_c, label.float())
            output_nc, _, _, _ = model_nc(data_o, inp, use_curvature=False, weight_fct=weight_fct)
            log_nc = torch.squeeze(m(output_nc))
            loss_simple_nc = loss_no_reduction(log_nc, label.float())
            label_new = (loss_simple_c < loss_simple_nc)
            
            
            output, e1, e2, edge_embedding = model(data_o,  inp, use_curvature=use_curvature, weight_fct=weight_fct)
            log = torch.squeeze(m(output))

            loss1 = loss_fct(log, label_new.float())
            loss = loss1
            loss_simple = loss_no_reduction(log, label_new.float())
            
            label_ids = label_new.to('cpu').numpy()
            y_label = y_label + label_ids.flatten().tolist()
            #y_pred = y_pred + output.flatten().tolist()
            y_pred = y_pred + log.flatten().tolist()
            outputs = np.asarray([1 if i else 0 for i in (np.asarray(y_pred) >= 0.5)])
            
            critical = torch.where(((label==1) & (log_c<0.5) & (log_nc>=0.5)) | ((label==0) & (log_c>=0.5) & (log_nc<0.5)), True, False)
            preds_batch = (log >= 0.5).int()
            critical_preds = log[critical]
            #print(critical_preds)
            
    return roc_auc_score(y_label, y_pred), average_precision_score(y_label, y_pred), f1_score(y_label, outputs), loss

def test_final_model(model, model_c, model_nc, loader, data_o, args, use_curvature=True, weight_fct='exp', final_train=False):
    m = torch.nn.Sigmoid()
    loss_fct = torch.nn.BCELoss()
    loss_no_reduction = torch.nn.BCELoss(reduction='none')
    b_xent = nn.BCEWithLogitsLoss()
    model.eval() #activates evaluation mode, e.g. no dropout
    y_pred = []
    y_label = []
    
    with torch.no_grad():
        for i, (label, inp, curv_batch) in enumerate(loader):
            if args.cuda:
                label = label.cuda()
            output_c, _, _, _ = model_c(data_o, inp, use_curvature=True, weight_fct=weight_fct)
            log_c = torch.squeeze(m(output_c))
            output_nc, _, _, _ = model_nc(data_o, inp, use_curvature=False, weight_fct=weight_fct)
            log_nc = torch.squeeze(m(output_nc))
            output, _ ,_ ,_ = model(data_o,  inp, use_curvature=use_curvature, weight_fct=weight_fct)
            log = torch.squeeze(m(output))
            
            pred = (log >= 0.5).int()
            log = log*log_c + (1-log)*log_nc
                
            loss1 = loss_fct(log, label.float())
            loss = loss1
            loss_simple = loss_no_reduction(log, label.float())
            
            label_ids = label.to('cpu').numpy()
            y_label = y_label + label_ids.flatten().tolist()
            #y_pred = y_pred + output.flatten().tolist()
            y_pred = y_pred + log.flatten().tolist()
            outputs = np.asarray([1 if i else 0 for i in (np.asarray(y_pred) >= 0.5)])
        
            
    return roc_auc_score(y_label, y_pred), average_precision_score(y_label, y_pred), f1_score(y_label, outputs), loss


def pred_model(args, data_o, train_loader, val_loader, test_loader):
    model_c, optimizer = Create_model(args)
    train_model(model_c, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=True)
    model_nc, optimizer = Create_model(args)
    train_model(model_nc, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=False)
    model_c.eval()
    model_nc.eval()
    model, optimizer = Create_model(args)
    train_pred_model(model, model_c, model_nc, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=False, weight_fct='exp')
    model.eval()
    print(test_final_model(model, model_c, model_nc, test_loader, data_o, args, use_curvature=False, weight_fct='exp'))


class GatingEnsemble(nn.Module):
    def __init__(self, modelA, modelB, input_dim):
        super(GatingEnsemble, self).__init__()
        self.modelA = modelA
        self.modelB = modelB
        
        # Das Gating-Netzwerk: Es nimmt den Input und gibt 2 Gewichte aus
        self.gater_conv = SAGEConv(input_dim, 16)
        self.gater_fc = nn.Linear(16, 2)
        self.pair_gater_fc = nn.Sequential(
            nn.Linear(16 + 16, 16),
            nn.ReLU(),
            nn.Dropout(p=0.1), # Zur Regularisierung
            nn.Linear(16, 2)   # Output: Gewichte für Modell A und Modell B
        )

    def forward(self, data_o, idx, use_curvature, weight_fct, tau=1.0, hard=False):
        #tau anpassen
        # 1. Experten-Vorhersagen holen (meist ohne Gradienten, falls fixiert)
        with torch.no_grad():
            outA, _, _, _ = self.modelA(data_o, idx, use_curvature=use_curvature, weight_fct=weight_fct)
            outB, _, _, _ = self.modelB(data_o, idx, use_curvature=use_curvature, weight_fct=weight_fct)
        
        # 2. Gating-Gewichte berechnen
        x, edge_index = data_o.x, data_o.edge_index
        g = F.relu(self.gater_conv(x, edge_index))
        edge_features = torch.cat([g[idx[0]], g[idx[1]]], dim=1)
        
        logits = self.pair_gater_fc(edge_features)
        
        #if self.training:
        #    pair_weights = F.gumbel_softmax(logits, tau=tau, hard=hard)
        #else:
        #    pair_weights = F.softmax(logits / tau, dim=1)

        #if self.training and torch.cuda.current_device() == 0: # Optional: Nur auf einer GPU printen
        #     print(f"Weights (first 5):\n{pair_weights[0:5, :]}")
        
        #pair_weights = F.softmax(self.pair_gater_fc(edge_features), dim=1)
        #print(pair_weights[0:5, :])
        
        #final_output = pair_weights[:, 0:1] * outA + pair_weights[:, 1:2] * outB
        
        
        return final_output, _, _, _
    
#from main
gating2 = False
if gating2:
    model_c, optimizer = Create_model(args)
    df_curvature = train_model(model_c, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=True, loss_curvature=False)[0]
    model_nc, optimizer = Create_model(args)
    df_no_curvature = train_model(model_nc, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=False,loss_curvature=False)[0]
    model_c.eval()
    model_nc.eval()
    m = torch.nn.Sigmoid()
    loss_fct = torch.nn.BCELoss()
    loss_no_reduction = torch.nn.BCELoss(reduction='none')
    y_pred = []
    y_label = []
    with torch.no_grad():
        for i, (label, idx, curv_batch) in enumerate(test_loader):
            if args.cuda:
                label = label.cuda()
                
            outA, _, _, _ = model_c(data_o, idx, use_curvature=True, weight_fct='exp')
            outB, _, _, _ = model_nc(data_o, idx, use_curvature=False, weight_fct='exp')
            x, edge_index = data_o.x, data_o.edge_index
            output = (outA + outB)/2.0
            #row, col = data_o.edge_index
            #node_degrees = degree(row, num_nodes=data_o.x.size(0))
            #deg_source = node_degrees[idx[0]]
            #deg_target = node_degrees[idx[1]]
            #weights = ((deg_source <= 15) | (deg_target <= 15)).float().unsqueeze(1)
            #output = weights*outA + (1.0-weights)*outB
            log = torch.squeeze(m(output))

            loss1 = loss_fct(log, label.float())
            loss = loss1
            loss_simple = loss_no_reduction(log, label.float())
            label_ids = label.to('cpu').numpy()
            y_label = y_label + label_ids.flatten().tolist()
            #y_pred = y_pred + output.flatten().tolist()
            y_pred = y_pred + log.flatten().tolist()
            outputs = np.asarray([1 if i else 0 for i in (np.asarray(y_pred) >= 0.5)])
    print(roc_auc_score(y_label, y_pred), average_precision_score(y_label, y_pred), f1_score(y_label, outputs))