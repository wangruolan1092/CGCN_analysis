import numpy as np
from torch.utils.data import Subset, DataLoader
from train import test

#we want to show that model1 is better than model2
#right now only for squared
def auc_significance(model1, model2, test_loader, data_o, args, compare='else'):
    diffs = []
    sum_model1 = 0
    sum_model2 = 0
    params = {'batch_size': args.batch, 'shuffle': True, 'num_workers': args.workers, 'drop_last': True}
    n = 100
    alpha = 0.05
    for i in range(n):
        original_test_set = test_loader.dataset
        indices = np.random.choice(len(original_test_set), size=len(original_test_set), replace=True)
        bootstrap_dataset = Subset(original_test_set, indices)
        bootstrap_loader = DataLoader(bootstrap_dataset, **params)
        if compare=='curvature':
            auc_model1 = test(model1, bootstrap_loader, data_o, args, use_curvature=False)[0]
            auc_model2 = test(model2, bootstrap_loader, data_o, args, use_curvature=True)[0]
        else:
            auc_model1 = test(model1, bootstrap_loader, data_o, args, use_curvature=True)[0]
            auc_model2 = test(model2, bootstrap_loader, data_o, args, use_curvature=True)[0]
        diffs.append(auc_model1 - auc_model2)
        sum_model1 += auc_model1
        sum_model2 += auc_model2

    
    sorted_diffs = np.sort(diffs)
    #compute (1-alpha) confidence interval
    lower = np.percentile(sorted_diffs, (alpha / 2) * 100)
    upper = np.percentile(sorted_diffs, (1 - alpha / 2) * 100)
    #compute empirical p-value
    p_value = np.mean(np.array(diffs) <= 0)

    print("lower", lower, "upper", upper, f"p-value: {p_value: .10f}")
    print("model 1", sum_model1/n, "model 2", sum_model2/n)
