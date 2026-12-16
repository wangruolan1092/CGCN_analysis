import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import copy

def hist(df, name):
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='curvature', hue='prediction', multiple="stack", bins=30, kde=True, palette='coolwarm')
    plt.title('Distribuation of curvature', fontsize=18)
    plt.xlabel('Curvature', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    file = 'finalplots/hist_' + name + '.png'
    plt.savefig(file, dpi=300)

def scatter_loss(df, name):
    sns.set_context("talk", rc={"font.size":12, "axes.labelsize":14})
    g = sns.lmplot(
            data=df,
            x='curvature',
            y='loss',
            hue='prediction',
            palette='coolwarm',
            scatter_kws={'alpha':0.3, 's':10},
            line_kws={'lw': 2},
            height=6,
            aspect=1.3
        )
    sns.regplot(
            data=df, x='curvature', y='loss', 
            scatter=False,      # no new points
            color='black',      
            label='Gesamt', 
            ax=g.ax,            # in the same window
            line_kws={'lw': 3, 'ls': '--'}
        )
    g.fig.suptitle('Loss vs Curvature', y=1.02)
    g.set_axis_labels("Curvature", "BCELoss")
    file = 'finalplots/scatter_loss_' + name + '.png'
    g.savefig(file, dpi=300, bbox_inches='tight') 
    
def scatter_uncertainty(df, name):
    sns.set_context("talk", rc={"font.size":12, "axes.labelsize":14})
    g = sns.lmplot(
            data=df,
            x='curvature',
            y='uncertainty',
            hue='prediction',
            palette='coolwarm',
            scatter_kws={'alpha':0.3, 's':10},
            line_kws={'lw': 2},
            height=6,
            aspect=1.3
        )
    sns.regplot(
            data=df, x='curvature', y='uncertainty', 
            scatter=False,      # no new points
            color='black',      
            label='Gesamt', 
            ax=g.ax,            # in the same window
            line_kws={'lw': 3, 'ls': '--'}
        )
    g.fig.suptitle('Loss vs Uncertainty', y=1.02)
    g.set_axis_labels("Curvature", "Uncertainty")
    file = 'finalplots/scatter_uncertainty_' + name + '.png'
    g.savefig(file, dpi=300, bbox_inches='tight')  

#not using this
def bin_plot(df_curvature, df_no_curvature, file):
    axes = plt.subplots(1,2, figsize=(8,4))[1]
    df_curvature['bins'] = pd.cut(df_curvature['curvature'], bins=30).apply(lambda x: x.mid).astype(float)
    sns.lineplot(data=df_curvature, x='bins', y='loss', marker='o', ax=axes[1])
    df_no_curvature['bins'] = pd.cut(df_no_curvature['curvature'], bins=30).apply(lambda x: x.mid).astype(float)
    sns.lineplot(data=df_no_curvature, x='bins', y='loss', marker='o', ax=axes[0])
    axes[1].set_title('With curvature')
    axes[0].set_title('Without curvature')
    plt.savefig(file, dpi=300)
    
def impro_loss(df1, df2, name): #df1 is the one we suppose is better
    df_total = pd.merge(df1, df2, on='edge_id', how='inner')

    conditions = [
        (df_total['prediction_x'] & df_total['prediction_y']),   # both true
        (df_total['prediction_x'] & ~df_total['prediction_y']),  # only curvature
        (~df_total['prediction_x'] & df_total['prediction_y']),  # only without curvature
        (~df_total['prediction_x'] & ~df_total['prediction_y'])  # none
    ]
    choices = [
        'both', 
        'only with curvature', 
        'only without curvature', 
        'none'
    ]
    df_total['pred_summary'] = np.select(conditions, choices, default='unknown')
    
    plt.figure(figsize=(10,8))
    sns.scatterplot(x=df_total['curvature_x'], y=df_total['loss_y']-df_total['loss_x'], hue=df_total['pred_summary'], alpha=0.5, palette='Set1')
    plt.legend(title='Correctly predicted by', fontsize=18)
    plt.xlabel('Curvature', fontsize=14)
    plt.ylabel('Improvement in loss', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.axhline(0, color='b')
    file = 'finalplots/improloss_' + name + '.png'
    plt.savefig(file, dpi=300)
    
def loss_vs_impro_loss(df_total, name):
    plt.figure(figsize=(10,8))
    sns.scatterplot(x=df_total['loss_x'], y=df_total['loss_y']-df_total['loss_x'], hue=df_total['pred_summary'], alpha=0.5, palette='Set1')
    plt.legend(title='Correctly predicted by')
    plt.xlabel('Loss (with curvature)')
    plt.ylabel('Improvement in loss')
    plt.axhline(0, color='b')
    file = 'plots/loss_improloss_' + name + '.png'
    plt.savefig(file, dpi=300)
    
def loss_vs_impro_loss_original(df_total, name):
    plt.figure(figsize=(10,8))
    sns.scatterplot(x=df_total['loss_y'], y=df_total['loss_y']-df_total['loss_x'], hue=df_total['pred_summary'], alpha=0.5, palette='Set1')
    plt.legend(title='Correctly predicted by')
    plt.xlabel('Loss (without curvature)')
    plt.ylabel('Improvement in loss')
    plt.axhline(0, color='k')
    file = 'plots/loss_improloss_original_' + name + '.png'
    plt.savefig(file, dpi=300)
    
def loss_loss(df_total, name):
    plt.figure(figsize=(10,8))
    sns.scatterplot(x=df_total['loss_y'], y=df_total['loss_x'], hue=df_total['pred_summary'], alpha=0.5, palette='Set1')
    plt.legend(title='Correctly predicted by')
    plt.xlabel('Loss (without curvature)')
    plt.ylabel('Loss (with curvature)')
    plt.axhline(0, color='k')
    file = 'plots/loss_loss_' + name + '.png'
    plt.savefig(file, dpi=300)