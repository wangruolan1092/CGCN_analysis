import torch
import numpy as np
#import pandas as pd
#from scipy import stats
#import matplotlib.pyplot as plt
#import seaborn as sns
#import copy
#from pathlib import Path
#from torch.utils.data import Subset, DataLoader, ConcatDataset
#from sklearn.model_selection import KFold
#from GraphRicciCurvature.OllivierRicci import OllivierRicci
#import sys

from parms_setting import settings
from data_preprocess import load_data
from instantiation import Create_model
from train import train_model

#from torch.utils.data import Subset, DataLoader
#from significance import auc_significance, corr_significance
#from figures import impro_loss, loss_vs_impro_loss, loss_vs_impro_loss_original, loss_loss, hist, scatter_loss, scatter_uncertainty
#from test_pipeline import step1, step2, step3, step4
#from gating import GatingEnsemble, pred_model
#from torch_geometric.utils import degree
#from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

#sets hardware devise
if torch.cuda.is_available():
    device = torch.device('cuda') 
    print('The code uses GPU...')
else:
    device = torch.device('cpu')
    print('The code uses CPU!!!')

# loads parameters settings from parms_setting.py
args = settings()

args.cuda = not args.no_cuda and torch.cuda.is_available()
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)
    
#for 10 different random seeds load data and then run CGCN and GCN on this data
args.layer=4
for i in range(1):
    args.seed = 9
    data_o, train_loader, val_loader, test_loader = load_data(args, fast=True)
    model, optimizer = Create_model(args)
    train_model(model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=True, save_df=True)
    model, optimizer = Create_model(args)
    train_model(model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=False, save_df=True)

"""
if args.significance:
    model_nocurv, optimizer_nocurv = Create_model(args)
    train_model(model_nocurv, optimizer_nocurv, data_o, train_loader, val_loader, test_loader, args, use_curvature=False)
    model, optimizer = Create_model(args)
    train_model(model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=True)
    auc_significance(model, model_nocurv, test_loader, data_o, args, 'curvature')
"""