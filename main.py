import torch
import numpy as np

from parms_setting import settings
from data_preprocess import load_data
from instantiation import Create_model
from train import train_model

# sets hardware device
if torch.cuda.is_available():
    device = torch.device('cuda')
    print('The code uses GPU...')
else:
    device = torch.device('cpu')
    print('The code uses CPU!!!')

# loads parameter settings from parms_setting.py
args = settings()

args.cuda = not args.no_cuda and torch.cuda.is_available()
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

# load the data, then train CGCN (with curvature) and the GCN baseline (without curvature) on it
args.layer=4
for i in range(1):
    args.seed = 9
    data_o, train_loader, val_loader, test_loader = load_data(args, fast=True)
    model, optimizer = Create_model(args)
    train_model(model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=True, save_df=True)
    model, optimizer = Create_model(args)
    train_model(model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=False, save_df=True)
