import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import copy
from pathlib import Path
from parms_setting import settings
from data_preprocess import load_data
from instantiation import Create_model
from train import train_model, test
from torch.utils.data import Subset, DataLoader
from analysis_scripts.significance import auc_significance
from analysis_scripts.figures import impro_loss, loss_vs_impro_loss, loss_vs_impro_loss_original, loss_loss, hist, scatter_loss, scatter_uncertainty

#test baseline and get plots
def step1(data_o, train_loader, val_loader, test_loader, args):
    print('basic model')
    model, optimizer = Create_model(args)
    df, auroc = train_model(model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=False)
    name = Path(args.in_file).stem
    hist(df, name)
    scatter_loss(df, name)
    scatter_uncertainty(df, name)
    return model, df, auroc #model_no_curvature

#test different weight fct in message passing process
def step2(data_o, train_loader, val_loader, test_loader,args ):
    print('curvature exp')
    model1, optimizer1 = Create_model(args)
    df_1, auroc_1 = train_model(model1, optimizer1, data_o, train_loader, val_loader, test_loader, args, use_curvature=True, weight_fct='exp')
    #print('curvature lin')
    #model2, optimizer2 = Create_model(args)
    #df_2, auroc_2 = train_model(model2, optimizer2, data_o, train_loader, val_loader, test_loader, args, use_curvature=True, weight_fct='lin')
    #if auroc_1 >= auroc_2:
    #    return model1, df_1, auroc_1 #model_curvature
    #else:
    #    return model2, df_2, auroc_2
    return model1, df_1, auroc_1

#test different weight fct in loss fct
def step3(data_o, train_loader, val_loader, test_loader, weight_fct_loss, use_curvature, ref_model, args):
    best_auroc = 0.5
    best_model = ref_model
    best_parms = (0.0, weight_fct_loss)
    for scale in [0.1, 0.2, 0.5, 1, 2]:
        print(weight_fct_loss, scale)
        temp_model, optimizer = Create_model(args)
        temp_auroc=train_model(temp_model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=use_curvature, loss_curvature=True, weight_fct_loss=weight_fct_loss, weight_scale=scale)[1]
        if temp_auroc > best_auroc:
            print('new best model')
            best_auroc = temp_auroc
            best_model = temp_model
            best_parms = (scale, weight_fct_loss)
    print('best parameters', best_parms, best_auroc)
    auc_significance(temp_model, ref_model, test_loader, data_o, args)
    
def step4(data_o, train_loader, val_loader, test_loader, df_curvature, df_no_curvature, args):
    name = Path(args.in_file).stem + '_curvcurv'
    hist(df_curvature, name)
    scatter_loss(df_curvature, name)
    scatter_uncertainty(df_curvature, name)
    impro_loss(df_curvature, df_no_curvature, name)