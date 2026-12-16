# CGCN_analysis

Official code for the paper

> **When Does Curvature Help? An Edge-Level Analysis of Curvature-Enhanced GCNs for PPI Prediction**
> [Authors] · [Preprint link]

The project studies **curvature graph convolutional networks (CGCNs)**: GCNs whose message passing is reweighted by the Ollivier-Ricci curvature (ORC) of each edge. The networks are trained for link prediction on protein-protein interaction (PPI) networks. Instead of reporting only aggregate scores, we analyze **at the level of single edges** when curvature helps compared to a plain GCN baseline, for example as a function of edge curvature, node degree, and community structure (Leiden clusters). We use this to test the *cluster separation hypothesis* and its relation to over-squashing.

## Repository structure

```
.
├── main.py                 # entry point: trains CGCN (with curvature) and the GCN baseline
├── parms_setting.py        # command-line arguments and default hyperparameters
├── data_preprocess.py      # loading, train/val/test split, negative sampling,
│                           # Ollivier-Ricci curvature, Leiden clustering, node features
├── layer.py                # CGCN model (1–4 curvature-weighted GCN layers + MLP decoder)
├── rewritten_GCN.py        # GCNConv adapted from PyTorch Geometric to weight messages by curvature
├── rewritten_loop.py       # self-loop utilities adapted from PyTorch Geometric (also handle curvature)
├── instantiation.py        # model and optimizer construction
├── train.py                # training/evaluation loop; writes per-edge result tables to df_new/
├── utils.py                # sparse-matrix helpers
├── data/                   # PPI edge lists (HuRI-PPI, PP-Decagon, PP-Pathways, PPT-Ohmnet)
├── df_new/                 # output folder for the per-edge result tables (CSV)
├── edge_level_analysis/    # notebooks for the edge-level and cluster-separation analysis
└── analysis_scripts/       # additional experiments (significance tests, SDRF rewiring,
                            # gating ensemble, curvature distributions, edge metrics, ...)
```

## Installation

Tested with Python 3.10+.

1. Install PyTorch for your platform/CUDA version following <https://pytorch.org/get-started/locally/>.
2. Install the PyTorch Geometric extensions matching your PyTorch and CUDA version, e.g. for PyTorch 2.10 with CUDA 12.8:
   ```bash
   pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.10.0+cu128.html
   ```
3. Install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Train CGCN and the GCN baseline on a dataset:

```bash
python main.py --in_file data/HuRI-PPI.edgelist
```

This
1. splits the positive edges into train/validation/test (70/10/20) and samples the same number of negative edges,
2. computes the Ollivier-Ricci curvature on the training graph only (to avoid leakage),
3. trains a CGCN with curvature and an identical GCN without curvature,
4. prints AUROC, AUPRC, F1 and the per-group accuracy (high/low degree × positive/negative curvature), and
5. writes per-edge result tables (predictions, losses, curvature, embeddings, degrees, clusters) to `df_new/`.

All hyperparameters are listed in `parms_setting.py` (`python main.py --help`); for example `--epochs`, `--lr`, `--batch`, `--feature_type`, `--rewiring`.

### Edge-level analysis

After running `main.py`, open the notebooks in `edge_level_analysis/`:

- `edge_analysis.ipynb`: compares CGCN and GCN edge by edge (loss vs. curvature, degree, …)
- `cluster_separation.ipynb`: tests the cluster separation hypothesis using Leiden communities

### Additional experiments

The scripts in `analysis_scripts/` are run from the repository root as modules, e.g.

```bash
python -m analysis_scripts.cluster
```

These scripts are exploratory. Some of them expect simulated graphs (`data/simulated*.edgelist`), which `analysis_scripts/prelims.py` can generate.

## Acknowledgements

The CGCN architecture builds on [original CGCN work: citation/link]. `rewritten_GCN.py` and `rewritten_loop.py` are adapted from [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric).

## Citation

```bibtex
@article{TODO,
  title  = {When Does Curvature Help? An Edge-Level Analysis of Curvature-Enhanced GCNs for PPI Prediction},
  author = {TODO},
  year   = {TODO}
}
```

## License

See [LICENSE](LICENSE).
