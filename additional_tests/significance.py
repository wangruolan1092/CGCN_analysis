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
    
#just works for squared right now, not curvature
def corr_significance(model1, model2, test_loader, data_o, args):
    #normal model at [0] and model_nocurv at [1]
    corr = [[],[]]
    corr_pos = [[], []]
    corr_neg = [[], []]

    params = {'batch_size': args.batch, 'shuffle': True, 'num_workers': args.workers, 'drop_last': True}
    n = 100
    alpha = 0.05
    for i in range(n):
        original_test_set = test_loader.dataset
        indices = np.random.choice(len(original_test_set), size=len(original_test_set), replace=True)
        bootstrap_dataset = Subset(original_test_set, indices)
        bootstrap_loader = DataLoader(bootstrap_dataset, **params)

        r1, p_value1, r_pos1, p_value_pos1, r_neg1, p_value_neg1 = test(model1, bootstrap_loader, data_o, args, squared=True)[4]
        r2, p_value2, r_pos2, p_value_pos2, r_neg2, p_value_neg2 = test(model2, bootstrap_loader, data_o, args, squared=False)[4]
        #I only append, if both p-values are significant, so I could probably loose information of only one is significant
        if(p_value1<0.05 and p_value2<0.05):
            corr[0].append(r1)
            corr[1].append(r2)
        if(p_value_pos1<0.05 and p_value_pos2<0.05):
            corr_pos[0].append(r_pos1)
            corr_pos[1].append(r_pos2)
        if(p_value_neg1<0.05 and p_value_neg2<0.05):
            corr_neg[0].append(r_neg1)
            corr_neg[1].append(r_neg2)
    
 
    if len(corr[0])>0:
        corr=np.array(corr)
        corr_mean1 = np.mean(corr[0])
        corr_mean2 = np.mean(corr[1])
        print("corr 1", corr_mean1, "corr 2", corr_mean2)
        corr_diff=corr[0]-corr[1]
        corr_sorted_diff = np.sort(corr_diff)
        corr_lower = np.percentile(corr_sorted_diff, (alpha / 2) * 100)
        corr_upper = np.percentile(corr_sorted_diff, (1 - alpha / 2) * 100)
        corr_p_value = np.mean(corr_diff <= 0)
        print("corr lower", corr_lower, "corr upper", corr_upper, f"corr p-value: {corr_p_value: .10f}")
            
    if len(corr_pos[0])>0:
        corr_pos=np.array(corr_pos)
        corr_pos_mean1 = np.mean(corr_pos[0])
        corr_pos_mean2 = np.mean(corr_pos[1])
        print("corr_pos 1", corr_pos_mean1, "corr_pos 2", corr_pos_mean2)
        corr_pos_diff=corr_pos[0]-corr_pos[1]
        corr_pos_sorted_diff = np.sort(corr_pos_diff)
        corr_pos_lower = np.percentile(corr_pos_sorted_diff, (alpha / 2) * 100)
        corr_pos_upper = np.percentile(corr_pos_sorted_diff, (1 - alpha / 2) * 100)
        corr_pos_p_value = np.mean(corr_pos_diff <= 0)
        print("corr_pos lower", corr_pos_lower, "corr_pos upper", corr_pos_upper, f"corr_pos p-value: {corr_pos_p_value: .10f}")
            
    if len(corr_neg[0])>0:
        corr_neg=np.array(corr_neg)
        corr_neg_mean1 = np.mean(corr_neg[0])
        corr_neg_mean2 = np.mean(corr_neg[1])
        print("corr_neg 1", corr_neg_mean1, "corr_neg 2", corr_neg_mean2)
        corr_neg_diff=corr_neg[0]-corr_neg[1]
        corr_neg_sorted_diff = np.sort(corr_neg_diff)
        corr_neg_lower = np.percentile(corr_neg_sorted_diff, (alpha / 2) * 100)
        corr_neg_upper = np.percentile(corr_neg_sorted_diff, (1 - alpha / 2) * 100)
        corr_neg_p_value = np.mean(corr_neg_diff <= 0)
        print("corr_neg lower", corr_neg_lower, "corr_neg upper", corr_neg_upper, f"corr_neg p-value: {corr_neg_p_value: .10f}")
            
        
