import copy
import time
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def train_model(model, optimizer, data_o, train_loader, val_loader, test_loader, args, use_curvature=True, loss_curvature=False, weight_fct='exp', weight_fct_loss='new', weight_scale=1.0, alpha=1, beta=5, gamma=2, curriculum=False, documentation=True, save_df=False):
    m = torch.nn.Sigmoid()
    loss_no_reduction = torch.nn.BCELoss(reduction='none')
    max_auc = 0
    max_epoch = 0

    if args.cuda:
        model.to('cuda')
        data_o.to('cuda')

    # Train model
    t_total = time.time()
    model_max = copy.deepcopy(model)
    print('Start Training...')

    curva_list = []
    pred_list = []
    loss_list = []
    id_list = []

    #for curriculum learning
    start_thresh = 1.0
    end_thresh = 0.0
    for epoch in range(args.epochs):
        t = time.time()
        if documentation:
            print('-------- Epoch ' + str(epoch + 1) + ' --------')
        y_pred_train = []
        y_label_train = []
        y_curv = []
        y_id = torch.empty(2, 0, dtype=torch.long)
        y_loss = []
        y_node1 = []
        y_node2 = []
        y_embedding1 = []
        y_embedding2 = []
        y_edge_embedding = []

        #for curriculum learning
        if args.epochs > 1:
            # 20% Warm-up, 60% Moving Window, 20% Cool-down
            warmup_epochs = int(args.epochs * 0.20)
            cooldown_epochs = int(args.epochs * 0.80)

            if epoch < warmup_epochs:
                progress = 0.0  # Stay flat at 0.0
            elif epoch < cooldown_epochs:
                # Move smoothly through this middle active window
                active_range = cooldown_epochs - warmup_epochs
                current_step = epoch - warmup_epochs
                progress = 0.5 * (1.0 - math.cos(math.pi * (current_step / active_range)))
            else:
                progress = 1.0  # Stay locked at 1.0
        else:
            progress = 1.0
        current_threshold = start_thresh + progress * (end_thresh - start_thresh)

        for i, (label, inp, curv_batch, cluster) in enumerate(train_loader):
            if args.cuda:
                label = label.cuda()
                curv_batch = curv_batch.cuda()
            model.train()
            optimizer.zero_grad()
            output, e1, e2, edge_embedding, curva = model(data_o,inp, use_curvature=use_curvature, weight_fct=weight_fct)
            log = torch.squeeze(m(output))
            loss_simple = loss_no_reduction(log, label.float())

            #calculate loss dependent on weight function
            weights = torch.ones_like(loss_simple)
            if loss_curvature:
                if weight_fct_loss == 'new':
                    weights_curv = m(-beta*curv_batch)
                    p_t = torch.where(label==1, log, 1-log)
                    weights_diff = (1-p_t+1e-8)**gamma
                    weights = 1 + alpha*weights_curv*weights_diff
                    weights = torch.where(torch.isinf(curv_batch), torch.ones_like(weights), weights)
                    loss_train = (loss_simple*weights).mean()
                weights = torch.where(torch.isinf(curv_batch), torch.ones_like(weights), weights)

            #currently the loss function and curriculum cannot be used at the same time
            if curriculum:
                hard_curv = curv_batch.flatten() <= current_threshold
                hard_mask = hard_curv.float()
                weights = 1.0 + 4.0 * hard_mask
                loss_train = (loss_simple * weights).mean()
            if (not loss_curvature) and (not curriculum):
                loss_train = loss_simple.mean()

            loss_train.backward()
            optimizer.step()

            label_ids = label.to('cpu').numpy()
            y_label_train = y_label_train + label_ids.flatten().tolist()
            y_pred_train = y_pred_train + log.flatten().tolist()
            y_loss = y_loss + loss_simple.flatten().tolist()
            y_id = torch.cat([y_id, torch.stack(inp)], dim=1)
            if epoch == args.epochs-1:
                y_curv = y_curv + curv_batch.tolist()
                y_node1 = y_node1 + inp[0].flatten().tolist()
                y_node2 = y_node2 + inp[1].flatten().tolist()
                y_embedding1 = y_embedding1 + e1.tolist()
                y_embedding2 = y_embedding2 + e2.tolist()
                y_edge_embedding = y_edge_embedding + edge_embedding.tolist()

            if documentation:
                if i % 100 == 0:
                    print('epoch: ' + str(epoch + 1) + '/ iteration: ' + str(i + 1) + '/ loss_train: ' + str(
                        loss_train.cpu().detach().numpy()) + ' current threshold:' + str(current_threshold))

        roc_train = roc_auc_score(y_label_train, y_pred_train)

        # validation after each epoch
        if not args.fastmode:
            roc_val, prc_val, f1_val, loss_val = test(model, val_loader, data_o, args, use_curvature=use_curvature, weight_fct=weight_fct, final_train=False, save_df=save_df, curriculum=curriculum)
            if roc_val > max_auc:
                model_max = copy.deepcopy(model)
                max_auc = roc_val
                max_epoch = epoch

            if documentation:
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

        # store per-epoch values; the ones from the best epoch are saved below
        curva_list.append(curva)
        pred_list.append(y_pred_train)
        loss_list.append(y_loss)
        id_list.append(y_id)

    final_curva = curva_list[max_epoch]
    final_pred = pred_list[max_epoch]
    final_loss = loss_list[max_epoch]
    final_id = id_list[max_epoch]
    device = final_curva.device
    t_id = y_id.to(device)
    curva_u = torch.min(data_o.edge_index[0], data_o.edge_index[1])
    curva_v = torch.max(data_o.edge_index[0], data_o.edge_index[1])
    curv_u = torch.min(t_id[0], t_id[1])
    curv_v = torch.max(t_id[0], t_id[1])
    id_u = torch.min(final_id[0], final_id[1])
    id_v = torch.max(final_id[0], final_id[1])
    num_nodes = int(curva_v.max()) + 1
    curva_flat_ids = curva_u * num_nodes + curva_v
    curv_flat_ids = curv_u * num_nodes + curv_v
    id_flat_ids = id_u * num_nodes +id_v
    max_flattened_id = num_nodes * num_nodes
    lookup_table = torch.full((max_flattened_id,), float('-inf'), dtype=torch.float, device=device)
    lookup_table[curva_flat_ids] = final_curva.squeeze()
    curva_sorted = lookup_table[curv_flat_ids]
    final_loss_tensor = torch.tensor(final_loss, dtype=torch.float, device=device)
    final_pred_tensor = torch.tensor(final_pred, dtype=torch.float, device=device)
    lookup_table_loss = torch.full((max_flattened_id,), float('-inf'), dtype=torch.float, device=device)
    lookup_table_loss[id_flat_ids] = final_loss_tensor.squeeze()
    loss_sorted = lookup_table_loss[curv_flat_ids]
    lookup_table_pred = torch.full((max_flattened_id,), float('-inf'), dtype=torch.float, device=device)
    lookup_table_pred[id_flat_ids] = final_pred_tensor.squeeze()
    pred_sorted = lookup_table_pred[curv_flat_ids]

    df_curv = pd.DataFrame({'label' : y_label_train, 'prediction' : pred_sorted.tolist(), 'loss' : loss_sorted.tolist(), 'curvature' : y_curv, 'curva': curva_sorted.tolist(), 'node1' : y_node1, 'node2' : y_node2, 'embedding1' : y_embedding1, 'embedding2' : y_embedding2, 'edge_embedding' : y_edge_embedding})

    name = Path(args.in_file).stem
    if args.rewiring:
        path = 'df_new/' + str(args.seed) + '_df_curv_cur_' + str(curriculum) + '_layer' + str(args.layer) + '_rewire_' + name + str(use_curvature) + '.csv'
    else:
        path = 'df_new/' + str(args.seed) + '_df_curv_cur_' + str(curriculum) + '_layer' + str(args.layer) + '_' + name + str(use_curvature) + '.csv'
    Path('df_new').mkdir(exist_ok=True)
    df_curv.to_csv(path, index=False, encoding='utf-8')

    print("Optimization Finished!")
    print("Total time elapsed: {:.4f}s".format(time.time() - t_total))

    # Testing
    auroc_test, prc_test, f1_test, loss_test = test(model_max, test_loader, data_o, args, use_curvature=use_curvature, weight_fct=weight_fct, final_train=True, save_df=save_df, curriculum=curriculum)
    print('loss_test: {:.4f}'.format(loss_test.item()), 'auroc_test: {:.4f}'.format(auroc_test),
          'auprc_test: {:.4f}'.format(prc_test), 'f1_test: {:.4f}'.format(f1_test))
    return auroc_test


def test(model, loader, data_o, args, use_curvature=True, weight_fct='exp', final_train=False, save_df=False, curriculum=False):
    m = torch.nn.Sigmoid()
    loss_fct = torch.nn.BCELoss()
    loss_no_reduction = torch.nn.BCELoss(reduction='none')
    model.eval()
    y_pred = []
    y_label = []
    y_loss = []
    y_curv = []
    y_node1 = []
    y_node2 = []
    y_embedding1 = []
    y_embedding2 = []
    y_edge_embedding = []
    y_cluster1 = []
    y_cluster2 = []
    y_node1_deg = []
    y_node2_deg = []

    with torch.no_grad():
        for i, (label, inp, curv_batch, cluster) in enumerate(loader):
            if args.cuda:
                label = label.cuda()

            output, e1, e2, edge_embedding, curva = model(data_o,  inp, use_curvature=use_curvature, weight_fct=weight_fct)
            log = torch.squeeze(m(output))

            loss = loss_fct(log, label.float())
            loss_simple = loss_no_reduction(log, label.float())
            #save all important information in a DataFrame
            if save_df and final_train:

                y_loss = y_loss + loss_simple.flatten().tolist()
                y_curv = y_curv + curv_batch.flatten().tolist()
                y_node1 = y_node1 + inp[0].flatten().tolist()
                y_node2 = y_node2 + inp[1].flatten().tolist()
                y_cluster1 = y_cluster1 + cluster[0].flatten().tolist()
                y_cluster2 = y_cluster2 + cluster[1].flatten().tolist()
                y_embedding1 = y_embedding1 + e1.tolist()
                y_embedding2 = y_embedding2 + e2.tolist()
                y_edge_embedding = y_edge_embedding + edge_embedding.tolist()

                _, _, y_node1_deg_new = zip(*[data_o.node_curv_stats_dict.get(int(i), ([], [], [])) for i in inp[0]])
                y_node1_deg = y_node1_deg + list(y_node1_deg_new)

                _, _, y_node2_deg_new = zip(*[data_o.node_curv_stats_dict.get(int(i), ([], [], [])) for i in inp[1]])
                y_node2_deg = y_node2_deg + list(y_node2_deg_new)

            label_ids = label.to('cpu').numpy()
            y_label = y_label + label_ids.flatten().tolist()
            y_pred = y_pred + log.flatten().tolist()
            outputs = np.asarray([1 if i else 0 for i in (np.asarray(y_pred) >= 0.5)])

        if final_train:
            if save_df:
                df_pos_neg = pd.DataFrame({'label' : y_label, 'prediction' : y_pred, 'loss' : y_loss, 'curvature' : y_curv, 'node1' : y_node1, 'node2' : y_node2, 'embedding1' : y_embedding1, 'embedding2' : y_embedding2, 'edge_embedding' : y_edge_embedding, 'node1_degree' :  y_node1_deg, 'node2_degree' : y_node2_deg, 'cluster1' : y_cluster1, 'cluster2' : y_cluster2})

                name = Path(args.in_file).stem
                if args.rewiring:
                    path = 'df_new/' + str(args.seed) + '_df_pos_neg_cur_' + str(curriculum) +  '_layer' + str(args.layer) + '_rewire_' + name + str(use_curvature) + '.csv'
                else:
                    path = 'df_new/' + str(args.seed) + '_df_pos_neg_cur_' + str(curriculum) +  '_layer' + str(args.layer) + '_' + name + str(use_curvature) + '.csv'
                Path('df_new').mkdir(exist_ok=True)
                df_pos_neg.to_csv(path, index=False, encoding='utf-8')

                #for analysis output
                deg_u = df_pos_neg['node1_degree']
                deg_v = df_pos_neg['node2_degree']
                df_pos_neg['edge_degree'] = (deg_u + deg_v) / 2
                d1 = df_pos_neg[['node1', 'node1_degree']].rename(columns={'node1': 'id', 'node1_degree': 'degree'})
                d2 = df_pos_neg[['node2', 'node2_degree']].rename(columns={'node2': 'id', 'node2_degree': 'degree'})
                df_nodes = pd.concat([d1, d2]).drop_duplicates('id').set_index('id')['degree']
                deg_threshold = df_nodes.median()*2
                df_pos_neg['degree_group'] = np.where(df_pos_neg['edge_degree'] >= deg_threshold, 'high_deg', 'low_deg')
                df_pos_neg['curv_group'] = np.where(df_pos_neg['curvature'] >= 0, 'pos_curv', 'neg_curv')
                df_pos_neg['group'] = df_pos_neg['degree_group'] + '_' + df_pos_neg['curv_group']
                if 'correct' not in df_pos_neg.columns:
                    df_pos_neg['correct'] = (df_pos_neg['prediction'].round() == df_pos_neg['label']).astype(int)
                group_stats = df_pos_neg.groupby('group')['correct'].agg(['mean', 'count'])
                group_stats = group_stats.rename(columns={'mean': 'accuracy', 'count': 'sample_size'})
                group_stats['error_rate'] = 1 - group_stats['accuracy']
                print("\n=== Per-group performance (pos & neg edges) ===")
                print(group_stats.sort_values('accuracy'))

                df_t = df_pos_neg[df_pos_neg['label']==1].copy()
                deg_u = df_t['node1_degree']
                deg_v = df_t['node2_degree']
                df_t['edge_degree'] = (deg_u + deg_v) / 2
                d1 = df_pos_neg[['node1', 'node1_degree']].rename(columns={'node1': 'id', 'node1_degree': 'degree'})
                d2 = df_pos_neg[['node2', 'node2_degree']].rename(columns={'node2': 'id', 'node2_degree': 'degree'})
                df_nodes = pd.concat([d1, d2]).drop_duplicates('id').set_index('id')['degree']
                deg_threshold = df_nodes.median()*2
                df_t['degree_group'] = np.where(df_t['edge_degree'] >= deg_threshold, 'high_deg', 'low_deg')
                df_t['curv_group'] = np.where(df_t['curvature'] >= 0, 'pos_curv', 'neg_curv')
                df_t['group'] = df_t['degree_group'] + '_' + df_t['curv_group']
                if 'correct' not in df_t.columns:
                    df_t['correct'] = (df_t['prediction'].round() == df_t['label']).astype(int)
                group_stats_t = df_t.groupby('group')['correct'].agg(['mean', 'count'])
                group_stats_t = group_stats_t.rename(columns={'mean': 'accuracy', 'count': 'sample_size'})
                group_stats_t['error_rate'] = 1 - group_stats_t['accuracy']
                print("\n=== Per-group performance (only pos edges) ===")
                print(group_stats_t.sort_values('accuracy'))

    return roc_auc_score(y_label, y_pred), average_precision_score(y_label, y_pred), f1_score(y_label, outputs), loss
